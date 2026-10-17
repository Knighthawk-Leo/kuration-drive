"""Segment-level consistency verdicts from window-level ego-motion scores.

A single 2 s window is noisy; a one-minute segment is not. A segment is

  INCONCLUSIVE  fewer than ``min_measured`` windows had enough turning to judge,
  INCONSISTENT  median zero-lag r < ``tau_corr``  or  |median lag - lag_center| > ``tau_lag``,
  CONSISTENT    otherwise.

``lag_center`` is the lag clean data shows anyway (the car's yaw trails the steering wheel by
~0.1 s), calibrated on clean segments. This mirrors the SDK's three-way action-state verdicts. The same rule is exposed three ways:
  * ``segment_verdicts()``                    plain function (reports, web UI, threshold tuning)
  * filter   ``drive/segment-verdict``        drops windows of INCONSISTENT segments in-pipeline
  * analyzer ``drive/segment-verdict``        explicit accumulate-then-summarize object
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np

CONSISTENT, INCONSISTENT, INCONCLUSIVE = "CONSISTENT", "INCONSISTENT", "INCONCLUSIVE"
DEFAULTS = {"tau_corr": 0.5, "tau_lag": 0.2, "min_measured": 3, "lag_center": 0.0}

PARAMETERS = {
    "type": "object",
    "properties": {
        "tau_corr": {"type": "number", "minimum": -1, "maximum": 1},
        "tau_lag": {"type": "number", "minimum": 0},
        "min_measured": {"type": "integer", "minimum": 1},
        "lag_center": {"type": "number"},
        "window_corr": {"type": "number", "minimum": -1, "maximum": 1},
    },
    "additionalProperties": False,
}


def verdict_for(windows: list[dict], tau_corr: float, tau_lag: float,
                min_measured: int, lag_center: float = 0.0) -> dict:
    m = [w for w in windows if w.get("ego_measured", 0) >= 0.5]
    out = {"n_windows": len(windows), "n_measured": len(m),
           "median_corr": float("nan"), "median_lag_s": float("nan")}
    if len(m) < min_measured:
        return {**out, "verdict": INCONCLUSIVE}
    corr = float(np.median([w["ego_corr"] for w in m]))
    lag = float(np.median([w["ego_lag_s"] for w in m]))
    bad = corr < tau_corr or abs(lag - lag_center) > tau_lag
    return {**out, "median_corr": corr, "median_lag_s": lag,
            "verdict": INCONSISTENT if bad else CONSISTENT}


def segment_verdicts(windows: Iterable[tuple[str, dict]], *, tau_corr=DEFAULTS["tau_corr"],
                     tau_lag=DEFAULTS["tau_lag"],
                     min_measured=DEFAULTS["min_measured"],
                     lag_center=DEFAULTS["lag_center"]) -> dict[str, dict]:
    """``windows`` = (source_id, feature dict) pairs -> ``{source_id: verdict dict}``."""
    by_src: dict[str, list[dict]] = defaultdict(list)
    for sid, feats in windows:
        by_src[sid].append(feats)
    return {sid: verdict_for(ws, tau_corr, tau_lag, min_measured, lag_center)
            for sid, ws in sorted(by_src.items())}


def segment_verdict_filter(segments, feature_names, *, seed=0, workers=1,
                           tau_corr=DEFAULTS["tau_corr"], tau_lag=DEFAULTS["tau_lag"],
                           min_measured=DEFAULTS["min_measured"],
                           lag_center=DEFAULTS["lag_center"], window_corr=None):
    """Kuration pre-pass filter: keep windows whose segment is not INCONSISTENT.

    With ``window_corr`` set, also drop individual measured windows whose zero-lag r is below
    it (a local glitch inside an otherwise fine segment).
    """
    verdicts = segment_verdicts(((s.source_id, s.features) for s in segments),
                                tau_corr=tau_corr, tau_lag=tau_lag, min_measured=min_measured,
                                lag_center=lag_center)
    kept = []
    for s in segments:
        if verdicts[s.source_id]["verdict"] == INCONSISTENT:
            continue
        f = s.features
        if (window_corr is not None and f.get("ego_measured", 0) >= 0.5
                and f.get("ego_corr", 1.0) < window_corr):
            continue
        kept.append(s)
    return kept


class SegmentVerdictAnalyzer:
    """Accumulate window scores (from any collect result) and summarize per segment."""

    def __init__(self, tau_corr=DEFAULTS["tau_corr"], tau_lag=DEFAULTS["tau_lag"],
                 min_measured=DEFAULTS["min_measured"], lag_center=DEFAULTS["lag_center"]):
        self.params = {"tau_corr": tau_corr, "tau_lag": tau_lag, "min_measured": min_measured,
                       "lag_center": lag_center}
        self._windows: list[tuple[str, dict]] = []

    def add_segments(self, segments) -> None:
        self._windows.extend((s.source_id, dict(s.features)) for s in segments)

    def summary(self) -> dict:
        per = segment_verdicts(self._windows, **self.params)
        counts = defaultdict(int)
        for v in per.values():
            counts[v["verdict"]] += 1
        return {"passed": counts[INCONSISTENT] == 0, "counts": dict(counts),
                "segments": per, "params": self.params}


def tune(clean: dict[str, list[dict]], *, far: float = 0.05, min_measured: int = 3) -> dict:
    """Pick thresholds from CLEAN segments only so ~``far`` of them would be flagged.

    lag_center = median clean lag; τ_corr = the (far/2) quantile of clean median r; τ_lag = the
    (1 - far/2) quantile of clean |median lag - lag_center| (each test spends half the budget).
    """
    v = [verdict_for(ws, -1.0, 1e9, min_measured) for ws in clean.values()]
    v = [x for x in v if x["verdict"] != INCONCLUSIVE]
    if not v:
        return {**DEFAULTS, "min_measured": min_measured, "n_clean": 0}
    corr = np.array([x["median_corr"] for x in v])
    lags = np.array([x["median_lag_s"] for x in v])
    center = float(np.median(lags))
    q = far / 2
    return {"tau_corr": float(np.quantile(corr, q)),
            "tau_lag": float(max(np.quantile(np.abs(lags - center), 1 - q), 0.1)),
            "lag_center": center, "min_measured": min_measured, "n_clean": int(len(corr)),
            "target_far": far}
