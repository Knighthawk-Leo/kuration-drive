"""kuration-drive: a Kuration SDK plugin that curates real driving logs.

Installed as the ``kuration.plugins`` entry point ``drive = "kdrive:register"``. Registers:

  adapter    drive/comma2k19            comma2k19 segment (.npz or raw folder) -> ticks
  transform  drive/ego-motion           action yaw vs optical-flow yaw (frames + CAN)
  transform  drive/ego-motion-imu       action yaw vs IMU yaw (CAN + gyro)
  filter     drive/segment-verdict      drop windows of INCONSISTENT segments
  method     drive/uniform              seeded uniform-random selection (random baseline)
  method     drive/stratified           equal windows per fixed-edge stratum of a metric
  operator   drive/consistency-filter   the filter above, with its feature space wired in
  operator   drive/maneuver-balance     equal windows per yaw-rate range (straight .. sharp)
  analyzer   drive/segment-verdict      per-segment CONSISTENT/INCONSISTENT/INCONCLUSIVE
"""
from __future__ import annotations

import zlib
from pathlib import PurePath

import numpy as np

__version__ = "0.1.0"
_COMMON = {"version": "1", "package": "kuration-drive", "stability": "experimental",
           "install_hint": "pip install -e .  (from the kuration-drive checkout)",
           "documentation": "docs/README.md"}


YAW_EDGES_DEG_S = (0.5, 1.0, 2.0, 4.0)   # straight | gentle | moderate | curve | sharp


def _hash01(seed, s) -> float:
    """Keyed on the source *file name*, so selections don't depend on where artifacts live."""
    return zlib.crc32(f"{seed}|{PurePath(str(s.source_id)).name}|{s.start_idx}".encode()) / 2**32


def uniform_priorities(segments, strategy=None, *, seed=0, workers=1, **_):
    """Deterministic pseudo-random priority per window (independent of pool order)."""
    return np.array([_hash01(seed, s) for s in segments], dtype=np.float64)


def stratified_priorities(segments, strategy=None, *, seed=0, workers=1, **_):
    """Round-robin over fixed-edge strata of one metric, random order inside each stratum.

    Kuration's ``.bin()`` cuts *quantile* bins, and equal counts per quantile bin reproduce the
    natural distribution -- the rare tail is never oversampled. Fixed value edges fix that: the
    top-n by this priority take one window per stratum in turn until a stratum runs dry.
    """
    params = getattr(strategy, "method_params", None) or {}
    metric = params.get("metric", "yaw_abs_mean")
    edges = np.asarray(params.get("edges", np.radians(YAW_EDGES_DEG_S)), dtype=np.float64)
    vals = np.array([s.features.get(metric, np.nan) for s in segments], dtype=np.float64)
    strata = np.digitize(np.nan_to_num(vals, nan=0.0), edges)
    # Rare-event flags get strata of their own, so e.g. braking is not crowded out by yaw.
    for j, flag in enumerate(params.get("flags", ())):
        on = np.array([s.features.get(flag, 0.0) > 0 for s in segments])
        strata[on & (strata <= len(edges))] = len(edges) + 1 + j
    u = np.array([_hash01(seed, s) for s in segments])
    rank = np.empty(len(segments))
    for k in np.unique(strata):
        idx = np.flatnonzero(strata == k)
        rank[idx[np.argsort(u[idx], kind="stable")]] = np.arange(len(idx))
    return -rank + 0.5 * u          # rank 0 of every stratum first, ties broken at random


def consistency_filter(pipeline, *, tau_corr=0.5, tau_lag=0.2, min_measured=3, lag_center=0.0,
                       window_corr=None):
    params = {"tau_corr": tau_corr, "tau_lag": tau_lag, "min_measured": min_measured,
              "lag_center": lag_center}
    if window_corr is not None:
        params["window_corr"] = window_corr
    return pipeline.filter("drive/segment-verdict",
                           feature_space=["ego_corr", "ego_lag_s", "ego_measured"], **params)


def maneuver_balance(pipeline, *, count=100, edges_deg_s=YAW_EDGES_DEG_S,
                     flags=("brake_rate", "lane_rate")):
    """Equal windows per observed-yaw range plus one stratum per rare-event flag.

    Expects ``yaw_abs_mean`` and the flag rates to be measured on the pipeline already.
    """
    return pipeline.sample("drive/stratified", n=count, metric="yaw_abs_mean",
                           edges=[float(np.radians(e)) for e in edges_deg_s], flags=list(flags))


def register() -> None:
    """Register every drive/* component (idempotent)."""
    from kuration import (default_registry, register_analyzer, register_batch_transform,
                          register_filter, register_method, register_operator)
    from kuration.core.adapters.base import register_adapter

    from . import adapter, ego_motion, verdicts

    have = lambda kind, name: name in default_registry.names(kind)  # noqa: E731
    ctx = {"lookbehind": {"field:action": ego_motion.LOOK_FRAMES},
           "lookahead": {"field:action": ego_motion.LOOK_FRAMES}}
    if not have("adapter", "drive/comma2k19"):
        register_adapter("drive/comma2k19", adapter.make_adapter,
                         description="comma2k19 driving segment (.npz or raw folder)", **_COMMON)
    if not have("transform", "drive/ego-motion"):
        register_batch_transform(
            "drive/ego-motion", ego_motion.EgoMotionVideo, outputs=ego_motion.OUTPUTS,
            inputs=("media:frame", "field:action"),
            media_requirements={"kind": "video-frame", "layout": "HWC"},
            resources={"num_gpus": 0, "preferred_batch_size": 64},
            parameters=ego_motion.PARAMETERS, **ctx,
            description="Action-implied yaw vs optical-flow yaw: r, lag, gain", **_COMMON)
    if not have("transform", "drive/ego-motion-imu"):
        register_batch_transform(
            "drive/ego-motion-imu", ego_motion.EgoMotionIMU, outputs=ego_motion.OUTPUTS,
            inputs=("field:action", "field:yaw_rate"),
            resources={"num_gpus": 0, "preferred_batch_size": 64},
            parameters=ego_motion.PARAMETERS, **ctx,
            description="Action-implied yaw vs IMU gyro yaw: r, lag, gain", **_COMMON)
    if not have("filter", "drive/segment-verdict"):
        register_filter("drive/segment-verdict", verdicts.segment_verdict_filter,
                        parameters=verdicts.PARAMETERS,
                        description="Drop windows of segments judged INCONSISTENT", **_COMMON)
    if not have("method", "drive/uniform"):
        register_method("drive/uniform", uniform_priorities,
                        capabilities={"whole_pool": True},
                        description="Seeded uniform-random selection", **_COMMON)
    if not have("method", "drive/stratified"):
        register_method("drive/stratified", stratified_priorities,
                        capabilities={"whole_pool": True},
                        parameters={"type": "object", "additionalProperties": False,
                                    "properties": {"metric": {"type": "string"},
                                                   "edges": {"type": "array",
                                                             "items": {"type": "number"}},
                                                   "flags": {"type": "array",
                                                             "items": {"type": "string"}}}},
                        description="Equal windows per fixed-edge stratum of one metric",
                        **_COMMON)
    if not have("operator", "drive/consistency-filter"):
        register_operator("drive/consistency-filter", consistency_filter,
                          parameters=verdicts.PARAMETERS,
                          description="Keep only action-state consistent driving", **_COMMON)
    if not have("operator", "drive/maneuver-balance"):
        register_operator("drive/maneuver-balance", maneuver_balance, parameters={
            "type": "object", "additionalProperties": False,
            "properties": {"count": {"type": "integer", "minimum": 1},
                           "edges_deg_s": {"type": "array", "items": {"type": "number"}},
                           "flags": {"type": "array", "items": {"type": "string"}}}},
            description="Equal windows per observed yaw-rate range", **_COMMON)
    if not have("analyzer", "drive/segment-verdict"):
        props = {k: v for k, v in verdicts.PARAMETERS["properties"].items()
                 if k != "window_corr"}
        register_analyzer("drive/segment-verdict", verdicts.SegmentVerdictAnalyzer,
                          parameters={"type": "object", "properties": props,
                                      "additionalProperties": False},
                          description="Per-segment action-state verdicts", **_COMMON)
