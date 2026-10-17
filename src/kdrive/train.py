"""Steering-prediction CNN: the proxy for "does curated data train a better model?".

Input: 3 consecutive 160x120 frames stacked to 9 channels, plus speed. Target: steering-wheel
angle at the last frame. Every arm trains for the same number of optimizer steps with the same
batch size, so arms differ only in *which* windows they sample from. Labels come from the arm's
own sources -- a poisoned segment that slipped through trains on its corrupted steering, exactly
as it would in production. Evaluation always uses the clean, held-out test routes.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .comma import load_npz
from .pipelines import clean_id, load_windows

CTX = 3            # frames per sample
STEER_SCALE = 10.0  # degrees -> network units


class _Store:
    """Frame memmaps + aligned steering/speed for every source a run touches."""

    def __init__(self, run_dir: Path, sources: list[str]):
        self.frames, self.steer, self.speed = {}, {}, {}
        for s in sorted(set(sources)):
            # bundles store paths relative to the run dir, so they can be copied anywhere
            seg, _ = load_npz(s if Path(s).exists() else run_dir / s)
            fr = np.load(run_dir / "frames" / f"{clean_id(s)}.npy", mmap_mode="r")
            n = min(len(fr), len(seg))
            self.frames[s], self.steer[s], self.speed[s] = fr, seg.steer_deg[:n], seg.speed_mps[:n]

    def sample(self, s: str, t: int):
        x = np.concatenate([self.frames[s][i] for i in range(t - CTX + 1, t + 1)], axis=-1)
        return x, self.speed[s][t], self.steer[s][t]


def _dataset(store: _Store, windows: list[dict], n: int, seed: int):
    import torch

    class WindowDataset(torch.utils.data.Dataset):
        """``n`` random (window, frame) draws; deterministic per index and seed."""

        def __len__(self):
            return n

        def __getitem__(self, i):
            rng = np.random.default_rng((seed, i))
            w = windows[rng.integers(len(windows))]
            n_frames = len(store.steer[w["source"]])
            t = int(rng.integers(max(w["start"], CTX - 1), min(w["end"], n_frames)))
            x, v, y = store.sample(w["source"], t)
            if rng.random() < 0.5:  # mirror: left/right flip with steering sign flip
                x, y = x[:, ::-1], -y
            return (torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1),
                    torch.tensor([v / 30.0], dtype=torch.float32),
                    torch.tensor([y / STEER_SCALE], dtype=torch.float32))

    return WindowDataset()


def build_model():
    import torch
    import torchvision

    class SteerNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            net = torchvision.models.resnet18(weights=None)
            net.conv1 = torch.nn.Conv2d(3 * CTX, 64, 7, 2, 3, bias=False)
            net.fc = torch.nn.Identity()
            self.backbone = net
            self.head = torch.nn.Sequential(torch.nn.Linear(512 + 1, 256), torch.nn.ReLU(),
                                            torch.nn.Linear(256, 1))

        def forward(self, x, v):
            x = x.float() / 127.5 - 1.0
            return self.head(torch.cat([self.backbone(x), v], dim=1))

    return SteerNet()


def _test_points(test_windows: list[dict], every: int = 5) -> list[tuple[dict, int]]:
    pts = []
    for w in test_windows:
        for t in range(max(w["start"], CTX - 1), w["end"], every):
            pts.append((w, t))
    return pts


def evaluate_model(model, store: _Store, test_windows, device, batch=512) -> dict:
    import torch

    model.eval()
    pts = _test_points(test_windows)
    errs, curve, straight = [], [], []
    with torch.no_grad():
        for i in range(0, len(pts), batch):
            chunk = pts[i:i + batch]
            xs, vs, ys = zip(*(store.sample(w["source"], t) for w, t in chunk))
            x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).to(device)
            v = torch.tensor(np.array(vs)[:, None] / 30.0, dtype=torch.float32, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(x, v).float().cpu().numpy()[:, 0] * STEER_SCALE
            e = np.abs(pred - np.array(ys))
            errs.extend(e)
            curve.extend(e[[w["curve_rate"] >= 0.5 for w, _ in chunk]])
            straight.extend(e[[w["yaw_abs_mean"] < math.radians(0.5) for w, _ in chunk]])
    model.train()
    mean = lambda a: float(np.mean(a)) if len(a) else float("nan")  # noqa: E731
    return {"mae_deg": mean(errs), "mae_curve_deg": mean(curve), "mae_straight_deg": mean(straight),
            "n_test": len(errs), "n_curve": len(curve), "n_straight": len(straight)}


MODEL_CONFIG = {"architecture": "resnet18-9ch+speed", "context_frames": CTX,
                "frame_shape": [120, 160, 3], "steer_scale_deg": STEER_SCALE,
                "speed_scale_mps": 30.0, "input_range": "uint8 RGB -> x/127.5-1"}


def save_weights(model, out_dir: Path, metrics: dict) -> Path:
    """Weights (safetensors when available, else a torch state dict) + config + metrics."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    try:
        from safetensors.torch import save_file
        path = out_dir / "model.safetensors"
        save_file(state, str(path))
    except ImportError:
        path = out_dir / "pytorch_model.bin"
        torch.save(state, path)
    (out_dir / "config.json").write_text(json.dumps(MODEL_CONFIG, indent=1))
    (out_dir / "metrics.json").write_text(json.dumps(
        {k: v for k, v in metrics.items() if k != "log"}, indent=1, default=str))
    return path


def run(run_dir: Path, *, arm: str, state: str, seed: int = 0, steps: int = 3000,
        batch: int = 256, lr: float = 3e-4, device: str = "auto", workers: int = 8,
        results_root: str = "results") -> dict:
    import pyarrow.parquet as pq
    import torch

    torch.manual_seed(seed)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA requested but torch {torch.__version__} (built for CUDA {torch.version.cuda}) sees "
            "no GPU. Check `nvidia-smi` inside the container, that the compose file grants GPUs, "
            "and that the torch wheel's CUDA version is supported by the host driver.")
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                       ("cpu" if device == "auto" else device))
    where = torch.cuda.get_device_name(dev) if dev.type == "cuda" else f"CPU ({torch.get_num_threads()} threads)"
    print(f"[train {arm} s{seed}] device {dev} = {where}; torch {torch.__version__}", flush=True)
    train_w = pq.read_table(run_dir / "arms" / f"{arm}_{state}.parquet").to_pylist()
    test_w = [r for r in load_windows(run_dir, state)
              if r["kind"] == "clean" and r["split"] == "test"]
    store = _Store(run_dir, [w["source"] for w in train_w] + [w["source"] for w in test_w])
    ds = _dataset(store, train_w, steps * batch, seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers,
                                     pin_memory=dev.type == "cuda", persistent_workers=workers > 0)
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=0.05)
    t0, log = time.time(), []
    for step, (x, v, y) in enumerate(dl, 1):
        x, v, y = x.to(dev, non_blocking=True), v.to(dev), y.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = torch.nn.functional.l1_loss(model(x, v).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps:
            log.append({"step": step, "loss": float(loss.detach())})
            print(f"[train {arm} s{seed}] step {step}/{steps} L1 {log[-1]['loss'] * STEER_SCALE:.2f} deg"
                  f"  {time.time() - t0:.0f}s", flush=True)
    metrics = evaluate_model(model, store, test_w, dev)
    out = {"run": run_dir.name, "arm": arm, "state": state, "seed": seed, "steps": steps,
           "batch": batch, "train_windows": len(train_w), "seconds": time.time() - t0,
           "device": str(dev), **metrics, "log": log}
    out["weights"] = str(save_weights(model, run_dir / "models" / f"{arm}_{state}_s{seed}", out))
    path = Path(results_root) / run_dir.name / "runs" / f"{arm}_{state}_s{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"[train {arm} s{seed}] test MAE {metrics['mae_deg']:.2f} deg, "
          f"curves {metrics['mae_curve_deg']:.2f} deg -> {path}")
    return out
