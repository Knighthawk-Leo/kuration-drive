"""Curation Explorer backend: FastAPI over artifacts/<run>/ and results/<run>/.

    uvicorn kdrive.webapp:app --reload        (docker compose up web)

Nothing heavy is recomputed here: window scores come from the features table, and threshold
changes only re-run the cheap segment-verdict rule, so the sliders respond instantly.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from . import verdicts as vd
from .comma import load_npz
from .ego_motion import action_yaw

ROOT = Path(os.environ.get("KDRIVE_ROOT", Path(__file__).resolve().parents[2]))
ART, RES, WEB = ROOT / "artifacts", ROOT / "results", ROOT / "src" / "web"

app = FastAPI(title="kuration-drive · Curation Explorer")


def _run_dir(run: str) -> Path:
    d = ART / run
    if not (d / "meta.json").exists() or "/" in run or run.startswith("."):
        raise HTTPException(404, f"unknown run {run!r}")
    return d


def _meta(run: str) -> dict:
    return json.loads((_run_dir(run) / "meta.json").read_text())


def _states(run: str) -> list[str]:
    return [s for s in ("video", "imu") if (_run_dir(run) / f"windows_{s}.parquet").exists()]


def _state(run: str, state: str | None) -> str:
    states = _states(run)
    if not states:
        raise HTTPException(404, f"run {run!r} has no scored windows yet (run `features`)")
    return state if state in states else states[0]


@lru_cache(maxsize=8)
def _windows_cached(path: str, mtime: float) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def _windows(run: str, state: str) -> list[dict]:
    p = _run_dir(run) / f"windows_{state}.parquet"
    return _windows_cached(str(p), p.stat().st_mtime)


def _thresholds(run: str, state: str, **override) -> dict:
    p = _run_dir(run) / f"thresholds_{state}.json"
    th = {**vd.DEFAULTS, **(json.loads(p.read_text()) if p.exists() else {})}
    th.update({k: v for k, v in override.items() if v is not None})
    return th


def _clean(x):
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


# ----------------------------------------------------------------------------- API

@app.get("/api/runs")
def runs():
    out = []
    for d in sorted(ART.glob("*/meta.json")):
        run = d.parent.name
        m = json.loads(d.read_text())
        out.append({"run": run, "video": m["video"], "segments": len(m["segments"]),
                    "states": _states(run),
                    "results": sorted(p.name for p in (RES / run).glob("summary_*.json"))})
    return out


@app.get("/api/{run}/summary")
def summary(run: str, state: str | None = None):
    state = _state(run, state)
    p = RES / run / f"summary_{state}.json"
    if not p.exists():
        raise HTTPException(404, f"no summary for {run}/{state}; run `evaluate`")
    return _clean(json.loads(p.read_text()))


@app.get("/api/{run}/segments")
def segments(run: str, state: str | None = None, fault: str = "none",
             tau_corr: float | None = None, tau_lag: float | None = None,
             min_measured: int | None = None):
    state = _state(run, state)
    th = _thresholds(run, state, tau_corr=tau_corr, tau_lag=tau_lag, min_measured=min_measured)
    params = {k: th[k] for k in ("tau_corr", "tau_lag", "min_measured", "lag_center")}
    rows = [r for r in _windows(run, state) if r["fault"] == fault]
    by_id: dict[str, list] = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r)
    poisoned = json.loads((_run_dir(run) / "poisoned.json").read_text())
    out = []
    for m in _meta(run)["segments"]:
        ws = by_id.get(m["id"])
        if not ws:
            continue
        v = vd.verdict_for(ws, **params)
        out.append({**m, **v, "poisoned_as": poisoned.get(m["id"])})
    return _clean({"state": state, "fault": fault, "thresholds": th, "segments": out})


@app.get("/api/{run}/segments/{sid}/trace")
def trace(run: str, sid: str, state: str | None = None, fault: str = "none",
          step: int = Query(2, ge=1, le=20)):
    state = _state(run, state)
    d = _run_dir(run)
    src = d / "segments" / f"{sid}.npz" if fault == "none" else d / "faulty" / f"{sid}__{fault}.npz"
    if not src.exists():
        raise HTTPException(404, "no such segment/fault")
    seg, extra = load_npz(src)
    s = slice(None, None, step)
    out = {"t": (np.arange(len(seg)) / 20.0)[s].round(2).tolist(),
           "action_yaw_deg_s": np.degrees(action_yaw(seg.steer_deg, seg.speed_mps))[s].tolist(),
           "imu_yaw_deg_s": np.degrees(seg.yaw_rate)[s].tolist(),
           "steer_deg": seg.steer_deg[s].tolist(), "speed_mps": seg.speed_mps[s].tolist(),
           "events": {k: extra[k][s].tolist() for k in ("curve", "lane_change", "hard_brake")
                      if k in extra}}
    flow = d / "flow" / f"{sid}.npy"
    calib = d / "flow_calib.json"
    if flow.exists() and calib.exists():
        px = json.loads(calib.read_text())["px_per_rad"]
        out["flow_yaw_deg_s"] = np.degrees(np.load(flow) / px)[s].tolist()
    out["windows"] = [{k: w[k] for k in ("start", "end", "ego_corr", "ego_lag_s", "ego_measured",
                                         "curve_rate", "lane_rate", "brake_rate")}
                      for w in _windows(run, state) if w["id"] == sid and w["fault"] == fault]
    out["has_frames"] = (d / "frames" / f"{sid}.npy").exists()
    out["n_frames"] = len(seg)
    return _clean(out)


@app.get("/api/{run}/segments/{sid}/preview.png")
def preview(run: str, sid: str):
    p = _run_dir(run) / "previews" / f"{sid}.png"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/png")


@app.get("/api/{run}/segments/{sid}/frame/{i}.jpg")
def frame(run: str, sid: str, i: int):
    p = _run_dir(run) / "frames" / f"{sid}.npy"
    if not p.exists():
        raise HTTPException(404)
    arr = np.load(p, mmap_mode="r")
    if not 0 <= i < len(arr):
        raise HTTPException(404)
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(arr[i]), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(buf.tobytes(), media_type="image/jpeg")


@app.get("/api/{run}/faults")
def faults(run: str, state: str | None = None, tau_corr: float | None = None,
           tau_lag: float | None = None, min_measured: int | None = None):
    from .pipelines import detection_table
    state = _state(run, state)
    th = _thresholds(run, state, tau_corr=tau_corr, tau_lag=tau_lag, min_measured=min_measured)
    return _clean({"state": state, "thresholds": th,
                   "table": detection_table(_windows(run, state), th),
                   "tuned": _thresholds(run, state)})


@app.get("/api/{run}/distribution")
def distribution(run: str, state: str | None = None):
    """Per-segment median r for clean vs each fault type (for the threshold histogram)."""
    state = _state(run, state)
    th = _thresholds(run, state)
    by: dict[tuple, list] = {}
    for w in _windows(run, state):
        by.setdefault((w["fault"], w["source"]), []).append(w)
    out: dict[str, dict] = {}
    for (fault, _), ws in by.items():
        v = vd.verdict_for(ws, -1.0, 1e9, th["min_measured"])
        if v["verdict"] == vd.INCONCLUSIVE:
            continue
        o = out.setdefault(fault, {"corr": [], "lag": []})
        o["corr"].append(v["median_corr"])
        o["lag"].append(v["median_lag_s"])
    return _clean({"state": state, "groups": out, "lag_center": th["lag_center"]})


@app.get("/results/{run}/{name}")
def result_file(run: str, name: str):
    p = RES / run / name
    if "/" in name or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/architecture.svg")
def architecture():
    return FileResponse(ROOT / "docs" / "architecture.svg", media_type="image/svg+xml")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
