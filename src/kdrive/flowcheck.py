"""Does optical-flow yaw measure real motion? Validate it against the IMU gyro.

The IMU is independent of both the camera and the CAN logs, so it is ground truth for the
"state" side of ``drive/ego-motion``. For every segment with video we compute the flow-yaw
series for a few candidate image bands, then pick the band with the best pooled correlation,
and calibrate the sign and scale (pixels/s per rad/s) that ``drive/ego-motion`` then uses.

Writes  artifacts/<run>/flow/<id>.npy          per-frame flow yaw (best band, calibrated sign)
        artifacts/<run>/flow_calib.json         band, sign, scale, correlations
        results/<run>/operator_validation.csv   per segment r(frames), r(1 s means)
"""
from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .comma import HZ, load_npz
from .ego_motion import _corr, flow_yaw

BANDS = {
    "far-field (default)": (0.15, 0.45, 0.20, 0.80),
    "horizon strip": (0.30, 0.50, 0.10, 0.90),
    "upper half": (0.00, 0.50, 0.00, 1.00),
}


def _bin_means(x: np.ndarray, n: int = int(HZ)) -> np.ndarray:
    m = len(x) // n
    return np.nanmean(x[:m * n].reshape(m, n), axis=1)


def _segment(args):
    run_dir, sid = args
    frames = np.load(Path(run_dir) / "frames" / f"{sid}.npy", mmap_mode="r")
    seg, _ = load_npz(Path(run_dir) / "segments" / f"{sid}.npz")
    n = min(len(frames), len(seg))
    return sid, seg.yaw_rate[:n], {b: flow_yaw(np.asarray(frames[:n]), band=band)
                                   for b, band in BANDS.items()}


def run(run_dir: Path, limit: int | None = None, jobs: int | None = None,
        results_root: str = "results") -> dict:
    meta = json.loads((run_dir / "meta.json").read_text())
    ids = [m["id"] for m in meta["segments"] if m.get("has_video")][:limit]
    if not ids:
        raise SystemExit(f"no segments with video in {run_dir}; ingest with --video first")
    import os
    with ProcessPoolExecutor(jobs or os.cpu_count()) as ex:
        segs = list(ex.map(_segment, [(str(run_dir), i) for i in ids]))

    # Pick the band and sign on the pooled 1 s means of all segments.
    def pooled(band):
        f = np.concatenate([_bin_means(fl[band]) for _, _, fl in segs])
        y = np.concatenate([_bin_means(yaw) for _, yaw, _ in segs])
        return _corr(f, y), f, y

    scores = {b: pooled(b)[0] for b in BANDS}
    best = max(scores, key=lambda b: abs(scores[b]))
    r, f, y = pooled(best)
    sign = 1.0 if r >= 0 else -1.0
    ok = np.isfinite(f) & np.isfinite(y)
    px_per_rad = float(np.polyfit(y[ok], sign * f[ok], 1)[0])

    (run_dir / "flow").mkdir(exist_ok=True)
    rows = []
    for sid, yaw, fl in segs:
        series = sign * fl[best]
        np.save(run_dir / "flow" / f"{sid}.npy", series)
        turning = float(np.nanstd(yaw))
        rows.append({"segment": sid, "frames": len(yaw),
                     "r_frames": _corr(series, yaw),
                     "r_1s_means": _corr(_bin_means(series), _bin_means(yaw)),
                     "imu_yaw_std_deg_s": float(np.degrees(turning))})
    calib = {"band_name": best, "band": list(BANDS[best]), "flow_sign": sign,
             "px_per_rad": px_per_rad, "pooled_r_1s_means": abs(r),
             "band_scores": {b: abs(v) for b, v in scores.items()}, "segments": len(segs)}
    (run_dir / "flow_calib.json").write_text(json.dumps(calib, indent=1))

    out = Path(results_root) / run_dir.name / "operator_validation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _scatter(f * sign, y, Path(results_root) / run_dir.name / "operator_validation.png", abs(r),
             px_per_rad)
    print(f"[flow] best band {best!r}: pooled r(1 s means) = {abs(r):.3f}, sign {sign:+.0f}, "
          f"{px_per_rad:.1f} px/s per rad/s; bands {calib['band_scores']}")
    return calib


def _scatter(f, y, path: Path, r: float, slope: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plotstyle import apply
    apply()
    ok = np.isfinite(f) & np.isfinite(y)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.scatter(np.degrees(y[ok]), f[ok], s=6, alpha=0.5, color="#2b8bff", linewidths=0)
    xs = np.linspace(np.degrees(y[ok]).min(), np.degrees(y[ok]).max(), 2)
    ax.plot(xs, np.radians(xs) * slope, color="#ff8800", lw=1.2)
    ax.set_xlabel("IMU yaw rate (deg/s)")
    ax.set_ylabel("optical-flow yaw (px/s)")
    ax.set_title(f"Flow yaw tracks the gyro: r = {r:.2f} (1 s means)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
