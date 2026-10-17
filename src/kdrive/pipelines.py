"""Kuration pipelines for the experiments.

features  run the ego-motion transform over every window of every source (clean segments and
          the fault bench) and keep the scored windows as a table
tune      choose verdict thresholds on CLEAN training-pool segments only
detect    recall per fault type and false-alarm rate (on held-out clean segments)
arms      four equal-size selections from the same poisoned pool, all through the SDK
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import kdrive
from . import verdicts as vd
from .adapter import NpyFrameProvider
from .schema import schema

WINDOW, STRIDE = 40, 20          # 2 s windows, 1 s stride at 20 Hz
ARMS = ("random", "filter_only", "balance_only", "curated")
WINDOW_COLS = ("curve_rate", "lane_rate", "brake_rate", "yaw_abs_mean")


def _meta(run_dir: Path) -> dict:
    return json.loads((run_dir / "meta.json").read_text())


def state_kind(run_dir: Path, state: str | None) -> str:
    if state:
        return state
    return "video" if _meta(run_dir)["video"] else "imu"


def transform_params(run_dir: Path, state: str) -> dict:
    """Video needs the flow sign/scale found by ``validate-flow``; IMU needs nothing."""
    if state != "video":
        return {}
    calib = run_dir / "flow_calib.json"
    if not calib.exists():
        raise SystemExit("run `validate-flow` first: drive/ego-motion needs flow_calib.json")
    c = json.loads(calib.read_text())
    # 0.01 rad/s of real yaw, expressed in flow units, gates "enough turning to judge".
    return {"flow_sign": c["flow_sign"], "band": c["band"],
            "min_state_std": 0.01 * abs(c["px_per_rad"])}


def base_pipeline(run_dir: Path, sources: list[str], state: str, frames_for: dict | None = None):
    """input -> [join_video] -> window -> drive/ego-motion[-imu] -> event measures."""
    from kuration import input

    kdrive.register()
    video = state == "video"
    # join_video() adds the media column (probed from the provider); the input schema must not.
    p = input(adapter="drive/comma2k19", sources=sources, schema=schema())
    if video:
        p = p.join_video(frames_for, provider=NpyFrameProvider(), on="frame_index")
    name = "drive/ego-motion" if video else "drive/ego-motion-imu"
    p = p.window(WINDOW, stride=STRIDE).transform(name, **transform_params(run_dir, state))
    return (p.measure("curve_rate", "rate", of="curve")
             .measure("lane_rate", "rate", of="lane_change")
             .measure("brake_rate", "rate", of="hard_brake")
             .measure("yaw_abs_mean", "mean", of="yaw_abs"))


def clean_id(source: str) -> str:
    """Segment id of a source path; ``<dongle>__<route>__<seg>[__<fault>]`` -> first 3 parts."""
    return "__".join(Path(source).stem.split("__")[:3])


def _frames_map(run_dir: Path, sources: list[str]) -> dict:
    """Faulty copies reuse their clean segment's frames (faults only touch the CAN logs)."""
    return {s: str(run_dir / "frames" / f"{clean_id(s)}.npy") for s in sources}


def _source_info(run_dir: Path) -> dict[str, dict]:
    meta = _meta(run_dir)
    info = {}
    for m in meta["segments"]:
        info[str(run_dir / "segments" / f"{m['id']}.npz")] = {
            "id": m["id"], "split": m["split"], "fault": "none", "kind": "clean"}
        if m["split"] == "pool":
            for f in meta["fault_types"]:
                info[str(run_dir / "faulty" / f"{m['id']}__{f}.npz")] = {
                    "id": m["id"], "split": "pool", "fault": f, "kind": "bench"}
    return info


def _collect_rows(result, info: dict) -> list[dict]:
    rows = []
    for s in result.all_segments:
        meta = info[s.source_id]
        rows.append({"source": s.source_id, **meta, "start": int(s.start_idx),
                     "end": int(s.end_idx),
                     **{k: float(v) for k, v in s.features.items() if not k.startswith("_")}})
    return rows


def features(run_dir: Path, state: str | None = None, workers: int = 1) -> Path:
    """Score every window once; the table feeds tuning, detection metrics and the web UI."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    state = state_kind(run_dir, state)
    info = _source_info(run_dir)
    if state == "video":
        info = {k: v for k, v in info.items()
                if (run_dir / "frames" / f"{v['id']}.npy").exists()}
    sources = sorted(info)
    p = base_pipeline(run_dir, sources, state, _frames_map(run_dir, sources))
    res = p.sample("drive/uniform", n=1).options(seed=7, workers=workers).collect()
    rows = _collect_rows(res, info)
    out = run_dir / f"windows_{state}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), out)
    print(f"[features] {len(rows)} windows from {len(sources)} sources ({state}) -> {out}")
    return out


def load_windows(run_dir: Path, state: str):
    import pyarrow.parquet as pq
    return pq.read_table(run_dir / f"windows_{state}.parquet").to_pylist()


def _by_source(rows, pred) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        if pred(r):
            out.setdefault(r["source"], []).append(r)
    return out


def tune(run_dir: Path, state: str | None = None, far: float = 0.05) -> dict:
    state = state_kind(run_dir, state)
    rows = load_windows(run_dir, state)
    clean_pool = _by_source(rows, lambda r: r["kind"] == "clean" and r["split"] == "pool")
    th = vd.tune(clean_pool, far=far)
    (run_dir / f"thresholds_{state}.json").write_text(json.dumps(th, indent=1))
    print(f"[tune] {state}: {th}")
    return th


def detection_table(rows: list[dict], th: dict) -> list[dict]:
    """Recall per fault type (bench copies) and false alarms on clean pool / clean test."""
    params = {k: th[k] for k in ("tau_corr", "tau_lag", "min_measured", "lag_center")}
    groups = {
        "clean_test (false alarms)": lambda r: r["kind"] == "clean" and r["split"] == "test",
        "clean_pool (false alarms, tuning set)":
            lambda r: r["kind"] == "clean" and r["split"] == "pool",
    }
    for f in sorted({r["fault"] for r in rows if r["kind"] == "bench"}):
        groups[f] = (lambda f: lambda r: r["kind"] == "bench" and r["fault"] == f)(f)
    table = []
    for name, pred in groups.items():
        per = [vd.verdict_for(ws, **params) for ws in _by_source(rows, pred).values()]
        n = len(per)
        flagged = sum(v["verdict"] == vd.INCONSISTENT for v in per)
        inconcl = sum(v["verdict"] == vd.INCONCLUSIVE for v in per)
        table.append({"group": name, "segments": n, "flagged": flagged,
                      "rate": flagged / n if n else float("nan"),
                      "inconclusive": inconcl})
    return table


def detect(run_dir: Path, state: str | None = None, results_root="results") -> list[dict]:
    import csv

    state = state_kind(run_dir, state)
    th = json.loads((run_dir / f"thresholds_{state}.json").read_text())
    table = detection_table(load_windows(run_dir, state), th)
    out = Path(results_root) / run_dir.name / f"fault_detection_{state}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(f"[detect] {r['group']:<40} {r['flagged']:>3}/{r['segments']:<3} "
              f"= {r['rate']:.2f}  (inconclusive {r['inconclusive']})")
    return table


# ----------------------------------------------------------------------------- arms

def arms_pool(run_dir: Path) -> tuple[list[str], dict[str, str]]:
    """Clean pool segments, with the poisoned ones replaced by their faulty copy."""
    poisoned = json.loads((run_dir / "poisoned.json").read_text())
    out, fault_of = [], {}
    for m in _meta(run_dir)["segments"]:
        if m["split"] != "pool":
            continue
        f = poisoned.get(m["id"])
        src = (run_dir / "faulty" / f"{m['id']}__{f}.npz") if f else \
            (run_dir / "segments" / f"{m['id']}.npz")
        out.append(str(src))
        fault_of[str(src)] = f or "none"
    return out, fault_of


def arm_pipeline(arm: str, base, n: int, th: dict):
    """The four arms differ only in these lines; every arm selects exactly ``n`` windows."""
    flt = {"tau_corr": th["tau_corr"], "tau_lag": th["tau_lag"],
           "min_measured": th["min_measured"], "lag_center": th["lag_center"],
           "window_corr": th.get("window_corr", 0.0)}
    if arm == "random":
        return base.sample("drive/uniform", n=n)
    if arm == "filter_only":
        return base.consistency_filter(**flt).sample("drive/uniform", n=n)
    if arm == "balance_only":
        return base.maneuver_balance(count=n)
    if arm == "curated":
        return base.consistency_filter(**flt).maneuver_balance(count=n)
    raise ValueError(arm)


def arms(run_dir: Path, state: str | None = None, frac: float = 0.35, workers: int = 1,
         results_root="results", config_root="src/configs/arms") -> list[dict]:
    import csv

    import pyarrow as pa
    import pyarrow.parquet as pq

    state = state_kind(run_dir, state)
    th = json.loads((run_dir / f"thresholds_{state}.json").read_text())
    sources, fault_of = arms_pool(run_dir)
    if state == "video":
        sources = [s for s in sources if Path(_frames_map(run_dir, [s])[s]).exists()]
    base = base_pipeline(run_dir, sources, state, _frames_map(run_dir, sources))
    (run_dir / "arms").mkdir(exist_ok=True)
    Path(config_root).mkdir(parents=True, exist_ok=True)

    # Poisoned copies have exactly as many windows as their clean original.
    clean_pool = {str(run_dir / "segments" / f"{clean_id(s)}.npz") for s in sources}
    pool_windows = sum(1 for r in load_windows(run_dir, state) if r["source"] in clean_pool)
    n = int(frac * pool_windows)
    comp = []
    for arm in ARMS:
        p = arm_pipeline(arm, base, n, th)
        res = p.options(seed=7, workers=workers).collect()
        sel = [{"source": s.source_id, "id": clean_id(s.source_id), "start": int(s.start_idx),
                "end": int(s.end_idx), "fault": fault_of[s.source_id],
                **{k: float(s.features.get(k, np.nan)) for k in WINDOW_COLS}}
               for s in res.selected]
        pq.write_table(pa.Table.from_pylist(sel), run_dir / "arms" / f"{arm}_{state}.parquet")
        cfg = {"arm": arm, "state": state, "n_target": n, "n_selected": len(sel), "seed": 7,
               "window": WINDOW, "stride": STRIDE, "thresholds": th,
               "pipeline": p.describe()}
        Path(config_root, f"{run_dir.name}_{arm}_{state}.json").write_text(
            json.dumps(cfg, indent=1, default=str))
        comp.append(composition(arm, sel, n_pool_windows=len(res.all_segments)))
        print(f"[arms] {arm:<13} {len(sel):>5} windows  faulty {comp[-1]['faulty_pct']:.1f}%  "
              f"curve {comp[-1]['curve_pct']:.1f}%  lane {comp[-1]['lane_pct']:.1f}%  "
              f"brake {comp[-1]['brake_pct']:.1f}%")
    pool_rows = [{"fault": fault_of[s.source_id], **{k: float(s.features.get(k, np.nan))
                                                      for k in WINDOW_COLS}}
                 for s in res.all_segments]
    comp.insert(0, composition("(whole pool)", pool_rows, n_pool_windows=len(pool_rows)))
    out = Path(results_root) / run_dir.name / f"arm_composition_{state}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comp[0]))
        w.writeheader()
        w.writerows(comp)
    return comp


def composition(arm: str, rows: list[dict], n_pool_windows: int) -> dict:
    n = max(len(rows), 1)
    pct = lambda pred: 100.0 * sum(1 for r in rows if pred(r)) / n  # noqa: E731
    return {"arm": arm, "windows": len(rows), "pool_windows": n_pool_windows,
            "faulty_pct": pct(lambda r: r["fault"] != "none"),
            "curve_pct": pct(lambda r: r["curve_rate"] >= 0.5),
            "lane_pct": pct(lambda r: r["lane_rate"] > 0),
            "brake_pct": pct(lambda r: r["brake_rate"] > 0),
            "mean_abs_yaw_deg_s": float(np.degrees(np.nanmean([r["yaw_abs_mean"] for r in rows])))
            if rows else float("nan")}
