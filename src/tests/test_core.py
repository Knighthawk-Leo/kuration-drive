"""Unit tests that need no dataset: alignment, faults, scoring math, optical-flow sign."""
import numpy as np
import pytest

from kdrive import comma, faults
from kdrive.ego_motion import action_yaw, flow_yaw, window_scores
from kdrive.verdicts import CONSISTENT, INCONCLUSIVE, INCONSISTENT, tune, verdict_for

HZ = 20


def synthetic_segment(n=1200, seed=0, sid="dongle|2018-01-01--00-00-00/3"):
    """Smooth random steering; IMU yaw = bicycle-model yaw lagging 2 frames + noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / HZ
    steer = np.convolve(rng.normal(0, 30, n), np.ones(40) / 40, mode="same")
    speed = np.full(n, 28.0)
    yaw = np.roll(action_yaw(steer, speed), 2) + rng.normal(0, 0.002, n)
    raw = {"frame_times": t, "steer_t": t, "steer_v": steer, "speed_t": t,
           "speed_v": speed[:, None], "gyro_t": t, "gyro_v": np.stack([0 * yaw, 0 * yaw, -yaw], 1)}
    return comma.align(sid, raw)


def test_align_yaw_sign_and_ids():
    seg = synthetic_segment()
    assert len(seg) == 1200
    assert np.corrcoef(seg.yaw_rate, action_yaw(seg.steer_deg, seg.speed_mps))[0, 1] > 0.9
    assert seg.safe_id == "dongle__2018-01-01--00-00-00__3"
    assert comma.route_of(seg.segment_id) == comma.route_of(seg.safe_id) == \
        "dongle__2018-01-01--00-00-00"


def test_faults_change_only_actions():
    seg = synthetic_segment()
    flipped = faults.inject(seg, "sign_flip")
    np.testing.assert_allclose(flipped.steer_deg, -seg.steer_deg)
    np.testing.assert_array_equal(flipped.yaw_rate, seg.yaw_rate)
    stuck = faults.inject(seg, "stuck")
    assert np.ptp(stuck.steer_deg) == 0
    late = faults.inject(seg, "shift_0.5s")
    np.testing.assert_allclose(late.steer_deg[100:], seg.steer_deg[90:-10], atol=1e-9)
    with pytest.raises(ValueError):
        faults.inject(seg, "teleport")


def test_choose_poisoned_is_balanced_and_seeded():
    ids = [f"s{i}" for i in range(50)]
    a, b = faults.choose_poisoned(ids, 0.1, 7), faults.choose_poisoned(ids, 0.1, 7)
    assert a == b and len(a) == 5
    assert sorted(a.values()) == sorted(faults.FAULT_TYPES)


def _scores(state, action, lb=30):
    act_ext = np.concatenate([np.zeros(lb), action, np.zeros(lb)])
    return window_scores(state, act_ext, lb, max_lag=30)


def test_window_scores_detect_flip_and_lag():
    t = np.arange(400) / HZ
    a = 0.05 * np.sin(2 * np.pi * 0.4 * t)
    good = _scores(a[100:140], a[100:140])
    assert good["ego_corr"] > 0.99 and good["ego_lag_s"] == 0 and good["ego_measured"] == 1
    flipped = _scores(a[100:140], -a[100:140])
    assert flipped["ego_corr"] < -0.99 and flipped["ego_gain"] < 0
    # action logged 10 frames late: state[t] matches action[t + 10]
    logged = np.roll(a, 10)                      # logged[t] = a[t - 10]
    s = window_scores(a[100:140], logged[70:170], 30, max_lag=30)
    assert s["ego_lag_s"] == pytest.approx(0.5)
    flat = _scores(np.zeros(40), np.zeros(40))
    assert flat["ego_measured"] == 0


def test_flow_yaw_sign_on_shifting_texture():
    """Camera yawing left makes the scene slide right in the image: positive flow."""
    rng = np.random.default_rng(1)
    tex = (rng.random((120, 400)) * 255).astype(np.uint8)
    import cv2
    tex = cv2.GaussianBlur(tex, (5, 5), 1.5)
    frames = np.stack([np.repeat(tex[:, 100 - 2 * i:260 - 2 * i, None], 3, 2) for i in range(10)])
    y = flow_yaw(frames)
    assert np.isnan(y[0]) and np.nanmedian(y[1:]) > 0


def test_verdicts_and_tuning():
    good = [{"ego_measured": 1, "ego_corr": 0.9, "ego_lag_s": -0.1}] * 5
    bad = [{"ego_measured": 1, "ego_corr": -0.8, "ego_lag_s": 0.4}] * 5
    straight = [{"ego_measured": 0, "ego_corr": 0.0, "ego_lag_s": 0.0}] * 5
    p = {"tau_corr": 0.5, "tau_lag": 0.2, "min_measured": 3, "lag_center": -0.1}
    assert verdict_for(good, **p)["verdict"] == CONSISTENT
    assert verdict_for(bad, **p)["verdict"] == INCONSISTENT
    assert verdict_for(straight, **p)["verdict"] == INCONCLUSIVE
    th = tune({f"s{i}": [{**good[0], "ego_corr": 0.6 + 0.01 * i}] * 4 for i in range(30)})
    assert 0.6 <= th["tau_corr"] <= 0.62 and th["lag_center"] == pytest.approx(-0.1)
