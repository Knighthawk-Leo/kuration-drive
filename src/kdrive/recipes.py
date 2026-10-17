"""Dataset recipes: a small declarative spec compiled to a Kuration pipeline.

The same spec drives two things that must agree:
  * ``preview()``  instant composition estimate from already-scored windows (API, no Kuration run)
  * ``compile()``  the real Kuration pipeline a worker runs to build the dataset

Both use the same selection rule (``kdrive.stratified_priorities`` / ``uniform_priorities``), so the
preview is what you get.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np

import kdrive
from .verdicts import INCONSISTENT

RARE_FLAGS = {"hard_brake": "brake_rate", "lane_change": "lane_rate"}

DEFAULT = {
    "name": "curated",
    "size": {"fraction": 0.35},                 # or {"windows": 3000}
    "split": "pool",                            # pool (training routes) | all
    "quality": {"drop_inconsistent": True, "window_min_corr": 0.0},
    "mix": {"mode": "stratified", "yaw_edges_deg_s": [0.5, 1.0, 2.0, 4.0],
            "rare_strata": ["hard_brake", "lane_change"]},
    "output": {"shards": True, "seed": 7},
}

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["name"],
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 80},
        "size": {"type": "object", "additionalProperties": False, "properties": {
            "windows": {"type": "integer", "minimum": 1},
            "fraction": {"type": "number", "exclusiveMinimum": 0, "maximum": 1}}},
        "split": {"enum": ["pool", "all"]},
        "quality": {"type": "object", "additionalProperties": False, "properties": {
            "drop_inconsistent": {"type": "boolean"},
            "window_min_corr": {"type": ["number", "null"], "minimum": -1, "maximum": 1}}},
        "mix": {"type": "object", "additionalProperties": False, "properties": {
            "mode": {"enum": ["natural", "stratified"]},
            "yaw_edges_deg_s": {"type": "array", "items": {"type": "number", "minimum": 0},
                                "maxItems": 12},
            "rare_strata": {"type": "array", "items": {"enum": sorted(RARE_FLAGS)}}}},
        "output": {"type": "object", "additionalProperties": False, "properties": {
            "shards": {"type": "boolean"}, "seed": {"type": "integer"}}},
    },
}

# The four experiment arms, as recipes.
ARM_RECIPES = {
    "random": {"name": "random", "quality": {"drop_inconsistent": False, "window_min_corr": None},
               "mix": {"mode": "natural"}},
    "filter_only": {"name": "filter_only", "mix": {"mode": "natural"}},
    "balance_only": {"name": "balance_only",
                     "quality": {"drop_inconsistent": False, "window_min_corr": None}},
    "curated": {"name": "curated"},
}


def normalize(spec: dict) -> dict:
    """Validate against ``SCHEMA`` (raises ValueError) and fill defaults."""
    from kuration.core.registry import validate_parameters  # the SDK's JSON-Schema subset
    validate_parameters(SimpleNamespace(kind="recipe", name=spec.get("name", "?"),
                                        parameters=SCHEMA), spec)
    out = copy.deepcopy(DEFAULT)
    for k, v in spec.items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    if "windows" in spec.get("size", {}):
        out["size"] = {"windows": spec["size"]["windows"]}
    return out


def target_size(spec: dict, pool_windows: int) -> int:
    s = spec["size"]
    return int(s["windows"]) if "windows" in s else max(1, int(s["fraction"] * pool_windows))


# ----------------------------------------------------------------------------- preview

def _ns(w: dict):
    return SimpleNamespace(source_id=w["source"], start_idx=w["start"], features=w)


def select(spec: dict, windows: list[dict], verdict_of: dict[str, str], th: dict) -> list[dict]:
    """Apply the recipe to scored window rows (``verdict_of``: segment key -> verdict)."""
    q = spec["quality"]
    pool = list(windows)
    if q.get("drop_inconsistent"):
        pool = [w for w in pool if verdict_of.get(w["segment"]) != INCONSISTENT]
        wmin = q.get("window_min_corr")
        if wmin is not None:
            pool = [w for w in pool if not (w["ego_measured"] >= 0.5 and w["ego_corr"] < wmin)]
    n = min(target_size(spec, len(windows)), len(pool))
    seed = spec["output"]["seed"]
    if spec["mix"]["mode"] == "stratified":
        strategy = SimpleNamespace(method_params={
            "metric": "yaw_abs_mean",
            "edges": [float(np.radians(e)) for e in spec["mix"]["yaw_edges_deg_s"]],
            "flags": [RARE_FLAGS[f] for f in spec["mix"]["rare_strata"]]})
        pr = kdrive.stratified_priorities([_ns(w) for w in pool], strategy, seed=seed)
    else:
        pr = kdrive.uniform_priorities([_ns(w) for w in pool], seed=seed)
    order = np.argsort(-pr, kind="stable")[:n]
    return [pool[i] for i in order]


def composition(rows: list[dict], verdict_of: dict[str, str]) -> dict:
    n = max(len(rows), 1)
    pct = lambda pred: round(100.0 * sum(1 for r in rows if pred(r)) / n, 2)  # noqa: E731
    return {"windows": len(rows),
            "flagged_pct": pct(lambda r: verdict_of.get(r["segment"]) == INCONSISTENT),
            "curve_pct": pct(lambda r: r["curve_rate"] >= 0.5),
            "lane_pct": pct(lambda r: r["lane_rate"] > 0),
            "brake_pct": pct(lambda r: r["brake_rate"] > 0),
            "mean_abs_yaw_deg_s": round(float(np.degrees(np.mean(
                [r["yaw_abs_mean"] for r in rows]))), 3) if rows else None}


def preview(spec: dict, windows: list[dict], verdict_of: dict[str, str], th: dict) -> dict:
    spec = normalize(spec)
    n = target_size(spec, len(windows))
    rnd = select({**spec, "quality": {"drop_inconsistent": False, "window_min_corr": None},
                  "mix": {**spec["mix"], "mode": "natural"}}, windows, verdict_of, th)
    sel = select(spec, windows, verdict_of, th)
    return {"target": n, "pool": composition(windows, verdict_of),
            "random": composition(rnd, verdict_of), "recipe": composition(sel, verdict_of),
            "short_by": max(0, n - len(sel))}


# ----------------------------------------------------------------------------- build

def compile_pipeline(spec: dict, base, th: dict, n: int):
    """Recipe -> Kuration pipeline over ``base`` (input/window/ego-motion/measures)."""
    p = base
    q = spec["quality"]
    if q.get("drop_inconsistent"):
        p = p.consistency_filter(tau_corr=th["tau_corr"], tau_lag=th["tau_lag"],
                                 min_measured=th["min_measured"], lag_center=th["lag_center"],
                                 window_corr=q.get("window_min_corr"))
    if spec["mix"]["mode"] == "stratified":
        return p.maneuver_balance(count=n, edges_deg_s=spec["mix"]["yaw_edges_deg_s"],
                                  flags=[RARE_FLAGS[f] for f in spec["mix"]["rare_strata"]])
    return p.sample("drive/uniform", n=n)


def output_spec(video: bool):
    from kuration import OutputSpec
    mods = {"action": {"dtype": "float32", "shape": [2], "source": "field:action"},
            "yaw_rate": {"dtype": "float32", "shape": [], "source": "field:yaw_rate"}}
    if video:
        mods["frames"] = {"dtype": "uint8", "shape": [120, 160, 3], "source": "media:frame"}
    return OutputSpec.from_dict({"shard_length": 40, "container": "npz", "modalities": mods})
