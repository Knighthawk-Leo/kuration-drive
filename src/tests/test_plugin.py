"""The drive/* components inside real Kuration pipelines (synthetic segments, no dataset)."""
import json

import numpy as np
import pytest

import kdrive
from kdrive import comma, events, faults
from kdrive.pipelines import base_pipeline, detection_table

from test_core import synthetic_segment


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A tiny run: 4 clean segments + a sign-flipped and a 1 s-late copy of each."""
    d = tmp_path_factory.mktemp("run")
    (d / "segments").mkdir()
    (d / "faulty").mkdir()
    segs = [synthetic_segment(seed=i, sid=f"dongle|2018-01-0{i + 1}--00-00-00/1") for i in range(4)]
    th = events.fit_thresholds(segs)
    meta = []
    for s in segs:
        comma.save_npz(s, d / "segments" / f"{s.safe_id}.npz", **events.flags(s, th))
        for f in ("sign_flip", "shift_1.0s"):
            comma.save_npz(faults.inject(s, f), d / "faulty" / f"{s.safe_id}__{f}.npz",
                           **events.flags(s, th))
        meta.append({"id": s.safe_id, "split": "pool"})
    (d / "meta.json").write_text(json.dumps({"video": False, "segments": meta,
                                             "fault_types": ["sign_flip", "shift_1.0s"]}))
    return d


def test_registration_is_idempotent():
    from kuration import default_registry
    kdrive.register()
    kdrive.register()
    for kind, name in [("adapter", "drive/comma2k19"), ("transform", "drive/ego-motion"),
                       ("transform", "drive/ego-motion-imu"), ("filter", "drive/segment-verdict"),
                       ("method", "drive/uniform"), ("method", "drive/stratified"),
                       ("operator", "drive/consistency-filter"),
                       ("operator", "drive/maneuver-balance"),
                       ("analyzer", "drive/segment-verdict")]:
        assert name in default_registry.names(kind), (kind, name)


def _sources(d):
    return sorted(str(p) for p in (d / "segments").glob("*.npz")) + \
        sorted(str(p) for p in (d / "faulty").glob("*.npz"))


def test_pipeline_scores_and_filters(run_dir):
    p = base_pipeline(run_dir, _sources(run_dir), "imu")
    res = p.sample("drive/uniform", n=1).options(seed=7).collect()
    rows = []
    for s in res.all_segments:
        kind = "bench" if "/faulty/" in s.source_id else "clean"
        fault = s.source_id.rsplit("__", 1)[1][:-4] if kind == "bench" else "none"
        rows.append({"source": s.source_id, "kind": kind, "fault": fault, "split": "test"
                     if kind == "clean" else "pool", **s.features})
    clean = [r for r in rows if r["kind"] == "clean" and r["ego_measured"] > 0.5]
    # synthetic yaw trails steering by 2 frames: zero-lag r is lower, the peak finds the lag
    assert np.median([r["ego_peak_corr"] for r in clean]) > 0.95
    assert np.median([r["ego_lag_s"] for r in clean]) == pytest.approx(-0.1)
    th = {"tau_corr": 0.5, "tau_lag": 0.2, "min_measured": 3, "lag_center": -0.1}
    table = {r["group"].split(" ")[0]: r for r in detection_table(rows, th)}
    assert table["clean_test"]["flagged"] == 0
    assert table["sign_flip"]["rate"] == 1.0 and table["shift_1.0s"]["rate"] == 1.0

    kept = p.consistency_filter(**th).sample("drive/uniform", n=10_000).options(seed=7).collect()
    assert kept.selected and all("/faulty/" not in s.source_id for s in kept.selected)


def test_stratified_takes_equal_windows_per_stratum():
    from types import SimpleNamespace

    def seg(i, yaw_deg, brake=0.0):
        return SimpleNamespace(source_id=f"/any/where/s{i % 7}.npz", start_idx=i,
                               features={"yaw_abs_mean": np.radians(yaw_deg), "brake_rate": brake})

    pool = ([seg(i, 0.2) for i in range(90)] + [seg(100 + i, 3.0) for i in range(10)]
            + [seg(200 + i, 0.2, brake=0.1) for i in range(5)])
    strategy = SimpleNamespace(method_params={"metric": "yaw_abs_mean",
                                              "edges": [float(np.radians(1.0))],
                                              "flags": ["brake_rate"]})
    pr = kdrive.stratified_priorities(pool, strategy, seed=3)
    top = [pool[i] for i in np.argsort(-pr, kind="stable")[:15]]
    assert sum(s.features["brake_rate"] > 0 for s in top) == 5            # whole rare stratum
    assert sum(s.features["yaw_abs_mean"] > np.radians(1) for s in top) == 5
    # file-name keyed: moving the artifacts directory does not change the selection
    moved = [SimpleNamespace(**{**vars(s), "source_id": s.source_id.replace("/any/where", "/x")})
             for s in pool]
    np.testing.assert_array_equal(pr, kdrive.stratified_priorities(moved, strategy, seed=3))


def test_maneuver_balance_runs_in_pipeline(run_dir):
    p = base_pipeline(run_dir, _sources(run_dir)[:4], "imu")
    sel = p.maneuver_balance(count=40, edges_deg_s=(0.5, 2.0)).options(seed=7).collect().selected
    assert len(sel) == 40
