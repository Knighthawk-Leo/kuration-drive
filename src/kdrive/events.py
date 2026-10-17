"""Per-frame 0/1 flags for the manoeuvres that are rare on a highway commute.

Rules use the IMU (what the car actually did), not the CAN steering log (what the logger says
the driver did), so a corrupted steering stream cannot invent or hide a manoeuvre.
Thresholds are fitted once on the training pool and then frozen (``fit_thresholds``).
"""
from __future__ import annotations

import numpy as np

from .comma import HZ, Segment


def _moving_mean(x: np.ndarray, n: int) -> np.ndarray:
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def _lateral_pulse(seg: Segment) -> np.ndarray:
    """Yaw rate with the slow road-curvature component removed (4 s high-pass)."""
    return seg.yaw_rate - _moving_mean(seg.yaw_rate, int(4 * HZ))


def fit_thresholds(segments: list[Segment], *, curve_pct: float = 90.0,
                   lane_pct: float = 97.0, brake_mps2: float = -2.0) -> dict:
    yaw = np.concatenate([np.abs(s.yaw_rate) for s in segments])
    pulse = np.concatenate([np.abs(_lateral_pulse(s)) for s in segments])
    return {"curve_yaw_rad_s": float(np.percentile(yaw, curve_pct)),
            "lane_pulse_rad_s": float(np.percentile(pulse, lane_pct)),
            "brake_mps2": float(brake_mps2),
            "lane_window_s": 3.0, "lane_max_heading_deg": 3.0}


def flags(seg: Segment, th: dict) -> dict[str, np.ndarray]:
    curve = (np.abs(seg.yaw_rate) > th["curve_yaw_rad_s"]).astype(np.float64)
    brake = (seg.accel_long < th["brake_mps2"]).astype(np.float64)

    # Lane change: a left pulse and a right pulse within ~3 s, with ~zero net heading change.
    pulse = _lateral_pulse(seg)
    w = int(th["lane_window_s"] * HZ)
    pos = pulse > th["lane_pulse_rad_s"]
    neg = pulse < -th["lane_pulse_rad_s"]
    heading = np.cumsum(seg.yaw_rate) / HZ
    lane = np.zeros(len(seg), dtype=np.float64)
    for i in np.flatnonzero(pos | neg):
        j = min(len(seg), i + w)
        opposite = neg[i:j] if pos[i] else pos[i:j]
        if opposite.any():
            dh = np.degrees(abs(heading[j - 1] - heading[i]))
            if dh < th["lane_max_heading_deg"]:
                lane[i:j] = 1.0
    return {"curve": curve, "lane_change": lane, "hard_brake": brake}
