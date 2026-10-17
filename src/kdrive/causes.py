"""Likely cause of an action-state mismatch, read off the scores we already compute.

The verdict says *whether* a recording's actions match its motion; the cause says *why not*,
which is what a fleet/data-ops team acts on (fix a clock, re-wire a sensor, replace one).
"""
from __future__ import annotations

import numpy as np

from .verdicts import CONSISTENT, INCONCLUSIVE, INCONSISTENT

CAUSES = {
    "ok": "actions match the observed motion",
    "insufficient_motion": "too little turning to judge (straight driving)",
    "clock_desync": "action stream is time-shifted against the camera/IMU",
    "reversed_sensor": "steering sign is inverted (wiring or calibration)",
    "stuck_sensor": "steering value is frozen while the vehicle turns",
    "weak_coupling": "actions and motion disagree without a lag/sign/stuck pattern",
}


STUCK_ACTION_STD = 0.003   # rad/s; clean turning windows are typically > 0.01


def classify(windows: list[dict], verdict: dict, th: dict) -> tuple[str, str]:
    """``(cause, human-readable detail)`` for one segment's windows and verdict."""
    v = verdict["verdict"]
    if v == INCONCLUSIVE:
        return "insufficient_motion", f"{verdict['n_measured']} of {verdict['n_windows']} " \
                                      "windows had enough turning"
    if v == CONSISTENT:
        return "ok", f"median r {verdict['median_corr']:.2f}"
    m = [w for w in windows if w.get("ego_measured", 0) >= 0.5]
    corr = verdict["median_corr"]
    lag = verdict["median_lag_s"] - th.get("lag_center", 0.0)
    gain = float(np.median([w["ego_gain"] for w in m])) if m else 0.0
    peak = float(np.median([w["ego_peak_corr"] for w in m])) if m else 0.0
    # A frozen action: the vehicle turns (window measured) but the action-implied yaw barely moves.
    flat = [w for w in m if w.get("ego_action_std", 1.0) < STUCK_ACTION_STD]
    if m and len(flat) >= 0.6 * len(m):
        return "stuck_sensor", f"{len(flat)}/{len(m)} turning windows show no steering change"
    if corr < -0.3 and gain < 0:
        return "reversed_sensor", f"median r {corr:.2f}, gain {gain:.2f}"
    if abs(lag) > th.get("tau_lag", 0.2) and peak >= corr:
        direction = "late" if lag > 0 else "early"
        return "clock_desync", f"action ~{abs(lag):.2f} s {direction} (peak r {peak:.2f} " \
                               f"vs {corr:.2f} at zero lag)"
    return "weak_coupling", f"median r {corr:.2f}, lag {lag:+.2f} s"


__all__ = ["CAUSES", "CONSISTENT", "INCONSISTENT", "INCONCLUSIVE", "classify"]
