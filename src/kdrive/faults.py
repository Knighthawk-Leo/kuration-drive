"""Synthetic action-state faults with exact labels.

Each fault corrupts only the CAN *action* stream (steering, and speed for time shifts). The
camera and the IMU stay untouched, so the corrupted segment looks like real sensor desync or a
miscalibrated steering sensor. Labels travel next to the data and are never curation inputs.
"""
from __future__ import annotations

import numpy as np

from .comma import Segment

FAULT_TYPES = ("shift_0.25s", "shift_0.5s", "shift_1.0s", "sign_flip", "stuck")


def _delay(x: np.ndarray, t: np.ndarray, seconds: float) -> np.ndarray:
    """The logged value shows up ``seconds`` late (clock desync): x'(t) = x(t - Δ)."""
    return np.interp(t - seconds, t, x)


def inject(seg: Segment, fault: str) -> Segment:
    """Return a corrupted copy of ``seg`` (``fault`` is one of ``FAULT_TYPES``)."""
    steer, speed = seg.steer_deg.copy(), seg.speed_mps.copy()
    if fault.startswith("shift_"):
        dt = float(fault.split("_")[1].rstrip("s"))
        steer, speed = _delay(steer, seg.t, dt), _delay(speed, seg.t, dt)
    elif fault == "sign_flip":
        steer = -steer
    elif fault == "stuck":
        steer = np.full_like(steer, np.median(steer))
    else:
        raise ValueError(f"unknown fault {fault!r}; expected one of {FAULT_TYPES}")
    return Segment(seg.segment_id, seg.t, steer, speed, seg.yaw_rate, seg.accel_long,
                   seg.positions, seg.preview_png, {**seg.meta, "fault": fault})


def choose_poisoned(pool_ids: list[str], frac: float, seed: int) -> dict[str, str]:
    """Pick ``frac`` of pool segments and assign fault types round-robin (balanced)."""
    rng = np.random.default_rng(seed)
    ids = sorted(pool_ids)
    k = max(len(FAULT_TYPES), int(round(frac * len(ids)))) if ids else 0
    k = min(k, len(ids))
    chosen = sorted(rng.choice(ids, size=k, replace=False).tolist())
    order = rng.permutation(k)
    return {chosen[i]: FAULT_TYPES[j % len(FAULT_TYPES)] for j, i in enumerate(order)}
