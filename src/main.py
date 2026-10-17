"""kuration-drive command line.

    python src/main.py demo                      # laptop: demo parquet, IMU state, no GPU
    python src/main.py ingest --run chunk1 --zip /workspace/data/Chunk_1.zip --video --jobs 32
    python src/main.py validate-flow --run chunk1
    python src/main.py features --run chunk1 --state video --workers 32
    python src/main.py tune|detect|arms --run chunk1 --state video
    python src/main.py train --run chunk1 --arm curated --seed 0      # A6000
    python src/main.py evaluate --run chunk1
    python src/main.py serve                     # Curation Explorer on :8000
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # `python src/main.py` from a checkout

DEMO_GLOB = "data/comma2k19/data/demo-*.parquet"
DEMO_URL = "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/data/"


def ensure_demo_data() -> None:
    """Fetch the 230 MB demo parquet (logs of 64 segments) if it is not there yet."""
    import urllib.request
    d = Path(DEMO_GLOB).parent
    d.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        name = f"demo-0000{i}-of-00003.parquet"
        if not (d / name).exists():
            print(f"[data] downloading {name} ...")
            urllib.request.urlretrieve(DEMO_URL + name, d / f"{name}.part")
            (d / f"{name}.part").rename(d / name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kdrive", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run_default = os.environ.get("KDRIVE_RUN", "demo")

    def cmd(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--run", default=run_default, help="artifacts/<run> (default: %(default)s)")
        p.add_argument("--artifacts", default="artifacts")
        return p

    p = cmd("ingest", "read comma2k19 -> aligned segments, splits, faults, frame cache")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--parquet", help="glob of demo parquet files")
    src.add_argument("--zip", help="Chunk zip: local path or https URL (range reads)")
    src.add_argument("--folder", help="unzipped Chunk_N directory")
    p.add_argument("--video", action="store_true", help="decode HEVC into the frame cache")
    p.add_argument("--limit", type=int)
    p.add_argument("--routes", type=int, help="zip: only the first N routes")
    p.add_argument("--per-route", type=int, help="zip: at most N segments per route")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--fault-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=7)

    for name, help_ in (("features", "score every window with drive/ego-motion[-imu]"),
                        ("tune", "fit verdict thresholds on clean pool segments"),
                        ("detect", "fault recall / false-alarm table"),
                        ("arms", "build the 4 equal-size arms through Kuration")):
        p = cmd(name, help_)
        p.add_argument("--state", choices=["imu", "video"])
        p.add_argument("--workers", type=int, default=1)

    p = cmd("validate-flow", "optical-flow yaw vs IMU yaw on segments with video")
    p.add_argument("--limit", type=int)

    p = cmd("train", "train the steering CNN on one arm (GPU)")
    p.add_argument("--arm", required=True)
    p.add_argument("--state", choices=["imu", "video"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default="auto")
    p.add_argument("--loader-workers", type=int, default=8)
    p.add_argument("--results", default="results", help="results root (smoke tests: elsewhere)")

    p = cmd("evaluate", "aggregate results into CSVs and charts")
    p.add_argument("--state", choices=["imu", "video"])

    p = cmd("publish", "publish the best seed of an arm to Hugging Face (only if the gate passes)")
    p.add_argument("--repo", required=True, help="e.g. your-user/kuration-drive-steer-curated")
    p.add_argument("--arm", default="curated")
    p.add_argument("--state", choices=["imu", "video"])
    p.add_argument("--private", action="store_true")
    p.add_argument("--force", action="store_true", help="publish even if the gate fails")

    p = cmd("demo", "laptop end-to-end: download demo parquet, ingest, features, arms")
    p.add_argument("--workers", type=int, default=1)

    p = sub.add_parser("serve", help="Curation Explorer web UI")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)

    a = ap.parse_args(argv)
    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("kdrive.webapp:app", host=a.host, port=a.port)
        return 0

    import kdrive
    kdrive.register()
    from kdrive import pipelines as pl
    run_dir = Path(a.artifacts) / a.run

    if a.cmd == "ingest":
        from kdrive import ingest
        kind, srcv = (("parquet", a.parquet) if a.parquet else
                      ("zip", a.zip) if a.zip else ("folder", a.folder))
        ingest.run(a.run, kind, srcv, out_root=a.artifacts, limit=a.limit, video=a.video,
                   jobs=a.jobs, routes=a.routes, per_route=a.per_route,
                   fault_frac=a.fault_frac, seed=a.seed)
    elif a.cmd == "features":
        pl.features(run_dir, a.state, workers=a.workers)
    elif a.cmd == "tune":
        pl.tune(run_dir, a.state)
    elif a.cmd == "detect":
        pl.detect(run_dir, a.state)
    elif a.cmd == "arms":
        pl.arms(run_dir, a.state, workers=a.workers)
    elif a.cmd == "validate-flow":
        from kdrive import flowcheck
        flowcheck.run(run_dir, limit=a.limit)
    elif a.cmd == "train":
        from kdrive import train
        train.run(run_dir, arm=a.arm, state=pl.state_kind(run_dir, a.state), seed=a.seed,
                  steps=a.steps, batch=a.batch, device=a.device, workers=a.loader_workers,
                  results_root=a.results)
    elif a.cmd == "evaluate":
        from kdrive import evaluate
        evaluate.run(run_dir, pl.state_kind(run_dir, a.state))
    elif a.cmd == "publish":
        import csv
        import json as _json

        from kdrive import publish
        state = pl.state_kind(run_dir, a.state)
        res = Path("results") / a.run
        with (res / f"steering_ab_{state}.csv").open() as fh:
            ab = list(csv.DictReader(fh))
        g = publish.gate(ab, arm=a.arm)
        print(f"[publish] gate: {g}")
        if not g["passed"] and not a.force:
            print("[publish] not publishing: curated is not clearly better than random.")
            return 2
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("set HF_TOKEN (a write token) in the environment")
        best = publish.best_seed(res, a.arm, state)
        model_dir = Path(best["weights"]).parent
        cfg = Path("src/configs/arms") / f"{a.run}_{a.arm}_{state}.json"
        card = publish.model_card(a.repo, best, gate_result=g, ab_rows=ab,
                                  recipe=_json.loads(cfg.read_text()) if cfg.exists() else None)
        extra = {"steering_ab.csv": res / f"steering_ab_{state}.csv"}
        if (res / f"steering_ab_{state}.png").exists():
            extra["steering_ab.png"] = res / f"steering_ab_{state}.png"
        print("[publish]", publish.publish_folder(model_dir, a.repo, token, card,
                                                  private=a.private, extra_files=extra))
    elif a.cmd == "demo":
        from kdrive import evaluate, ingest
        ensure_demo_data()
        if not (run_dir / "meta.json").exists():
            ingest.run(a.run, "parquet", DEMO_GLOB, out_root=a.artifacts, fault_frac=0.1)
        pl.features(run_dir, "imu", workers=a.workers)
        pl.tune(run_dir, "imu")
        pl.detect(run_dir, "imu")
        pl.arms(run_dir, "imu", workers=a.workers)
        evaluate.run(run_dir, "imu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
