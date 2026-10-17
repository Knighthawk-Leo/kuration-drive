"""Build a run directory from raw comma2k19 data.

artifacts/<run>/
  meta.json               segment list, routes, event thresholds, whether video exists
  splits.json             route-level train-pool / test split (frozen, seeded)
  segments/<id>.npz       aligned clean segment + event flags
  frames/<id>.npy         (N, 120, 160, 3) uint8 RGB frame cache       [video sources only]
  previews/<id>.png       first frame from comma
  faulty/<id>__<f>.npz    one corrupted copy per pool segment and fault type (detection bench)
  poisoned.json           the 10% of pool segments swapped for a faulty copy in the arms pool
"""
from __future__ import annotations

import glob
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import comma, events, faults
from .comma import Segment
from .schema import FRAME_SHAPE


def decode_hevc(data: bytes, fps: float = 20.0) -> np.ndarray:
    """Raw HEVC elementary stream -> (N, 120, 160, 3) uint8 RGB via ffmpeg."""
    h, w, _ = FRAME_SHAPE
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "hevc", "-r", str(fps), "-i", "pipe:0",
           "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    out = subprocess.run(cmd, input=data, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.uint8).reshape(-1, h, w, 3)


def _zip_worker(args):
    """Read + decode one zip segment (runs in a worker process with its own zip handle)."""
    zip_src, prefix, run_dir, video = args
    from .remote_zip import open_zip
    zf = open_zip(zip_src)
    seg = comma.read_zip_member(zf, prefix)
    n_video = None
    if video:
        frames = decode_hevc(zf.read(f"{prefix}/video.hevc"))
        n = min(len(frames), len(seg))
        n_video = len(frames)
        seg = seg.trimmed(n)
        np.save(Path(run_dir) / "frames" / f"{seg.safe_id}.npy", frames[:n])
    return seg, n_video


def select_prefixes(prefixes: list[str], *, routes: int | None = None,
                    per_route: int | None = None, limit: int | None = None) -> list[str]:
    """Keep whole routes (so the route-level split stays meaningful), then cap per route."""
    if routes:
        keep = sorted({p.rsplit("/", 1)[0] for p in prefixes})[:routes]
        prefixes = [p for p in prefixes if p.rsplit("/", 1)[0] in keep]
    if per_route:
        capped, seen = [], {}
        for p in prefixes:
            r = p.rsplit("/", 1)[0]
            if seen.get(r, 0) < per_route:
                capped.append(p)
                seen[r] = seen.get(r, 0) + 1
        prefixes = capped
    return prefixes[:limit]


def read_source(kind: str, src: str, run_dir: Path, *, limit: int | None, video: bool,
                jobs: int, routes: int | None = None,
                per_route: int | None = None) -> list[tuple[Segment, int | None]]:
    if kind == "parquet":
        segs = [s for f in sorted(glob.glob(src)) for s in comma.iter_parquet(f)]
        return [(s, None) for s in segs[:limit]]
    if kind == "folder":
        dirs = sorted(Path(p).parent.parent for p in glob.glob(f"{src}/*/*/global_pose/frame_times"))
        return [(comma.read_folder(d), None) for d in dirs[:limit]]
    if kind == "zip":
        from .remote_zip import open_zip
        prefixes = select_prefixes(comma.zip_segments(open_zip(src)), routes=routes,
                                   per_route=per_route, limit=limit)
        work = [(src, p, str(run_dir), video) for p in prefixes]
        if jobs > 1:
            with ProcessPoolExecutor(jobs) as ex:
                return list(ex.map(_zip_worker, work))
        return [_zip_worker(w) for w in work]
    raise ValueError(f"unknown source kind {kind!r}")


def split_routes(routes: list[str], test_frac: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    routes = sorted(set(routes))
    k = max(1, int(round(test_frac * len(routes))))
    test = sorted(rng.choice(routes, size=k, replace=False).tolist())
    return {"seed": seed, "test_frac": test_frac, "test_routes": test,
            "pool_routes": [r for r in routes if r not in test]}


def run(run_name: str, kind: str, src: str, *, out_root="artifacts", limit=None, video=False,
        jobs=1, routes=None, per_route=None, test_frac=0.2, fault_frac=0.1, seed=7) -> Path:
    run_dir = Path(out_root) / run_name
    for sub in ("segments", "frames", "previews", "faulty"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    loaded = read_source(kind, src, run_dir, limit=limit, video=video, jobs=jobs, routes=routes,
                         per_route=per_route)
    segs = [s for s, _ in loaded]
    print(f"[ingest] {len(segs)} segments from {kind}:{src}")

    splits = split_routes([comma.route_of(s.segment_id) for s in segs], test_frac, seed)
    pool = [s for s in segs if comma.route_of(s.segment_id) in splits["pool_routes"]]
    th = events.fit_thresholds(pool)       # frozen here, before any arm is built

    seg_meta = []
    for (s, n_video) in loaded:
        fl = events.flags(s, th)
        comma.save_npz(s, run_dir / "segments" / f"{s.safe_id}.npz", **fl)
        if s.preview_png:
            (run_dir / "previews" / f"{s.safe_id}.png").write_bytes(s.preview_png)
        route = comma.route_of(s.segment_id)
        seg_meta.append({
            "id": s.safe_id, "segment_id": s.segment_id, "route": route,
            "split": "test" if route in splits["test_routes"] else "pool",
            "n_frames": len(s), "video_frames": n_video,
            "has_video": (run_dir / "frames" / f"{s.safe_id}.npy").exists(),
            **{f"{k}_frac": float(v.mean()) for k, v in fl.items()},
            "mean_speed": float(s.speed_mps.mean()),
        })

    # Detection bench: every pool segment x every fault type. Arms pool: 10% swapped in.
    for s in pool:
        fl = events.flags(s, th)   # flags come from the IMU, which faults never touch
        for f in faults.FAULT_TYPES:
            comma.save_npz(faults.inject(s, f), run_dir / "faulty" / f"{s.safe_id}__{f}.npz", **fl)
    poisoned = faults.choose_poisoned([s.safe_id for s in pool], fault_frac, seed)

    meta = {"run": run_name, "source": {"kind": kind, "src": src}, "video": video,
            "event_thresholds": th, "segments": seg_meta, "fault_types": list(faults.FAULT_TYPES)}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    (run_dir / "splits.json").write_text(json.dumps(splits, indent=1))
    (run_dir / "poisoned.json").write_text(json.dumps(poisoned, indent=1))
    print(f"[ingest] routes: {len(splits['pool_routes'])} pool / {len(splits['test_routes'])} test;"
          f" segments: {len(pool)} pool / {len(segs) - len(pool)} test;"
          f" poisoned {len(poisoned)}; video={'yes' if video else 'no'}")
    return run_dir
