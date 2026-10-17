"""Ego-motion consistency for continuous vehicle controls: ``drive/ego-motion[-imu]``.

Kuration's pixel-shift asks "did the camera move the way key W says it should?" for isolated
key presses. Steering is continuous and always on, so we ask the continuous version of the
same question: does the yaw rate *implied by the actions* (bicycle model on CAN steering and
speed) track the yaw rate *observed in the state*, with no time lag?

The observed state is either
  * ``drive/ego-motion``      optical-flow yaw from the forward camera (far-field band), or
  * ``drive/ego-motion-imu``  the IMU gyro (independent ground truth; also the laptop path,
                              because the demo parquet has no video).

Per window outputs (scalars, usable by ``.filter``/``.bin``/``.sample``):
  ego_corr       Pearson r(state, action) at zero lag          sign flip -> negative
  ego_peak_corr  best r over lags in ±max_lag_s
  ego_lag_s      lag of that best r (+ = action logged late)  clock desync -> |lag| > 0
  ego_gain       least-squares slope state ~ action at zero lag
  ego_state_std  std of the observed yaw
  ego_action_std std of the action-implied yaw (rad/s)          stuck sensor -> ~0
  ego_measured   1 if the window has enough turning to judge, else 0 (inconclusive)
"""
from __future__ import annotations

import numpy as np

from .comma import HZ

OUTPUTS = ("ego_corr", "ego_peak_corr", "ego_lag_s", "ego_gain", "ego_state_std",
           "ego_action_std", "ego_measured")
# RAV4 (Chunk 1/2 car): wheelbase 2.66 m, steering ratio ~15.
WHEELBASE_M = 2.66
STEER_RATIO = 15.0

PARAMETERS = {
    "type": "object",
    "properties": {
        "max_lag_s": {"type": "number", "minimum": 0, "maximum": 3},
        "min_state_std": {"type": "number", "minimum": 0},
        "min_action_std": {"type": "number", "minimum": 0},
        "flow_sign": {"type": "number", "enum": [-1, 1]},
        "band": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
    },
    "additionalProperties": False,
}
LOOK_FRAMES = int(1.5 * HZ)


def action_yaw(steer_deg: np.ndarray, speed_mps: np.ndarray) -> np.ndarray:
    """Kinematic bicycle model: yaw rate (rad/s, + = left) implied by steering and speed."""
    road_wheel = np.radians(np.asarray(steer_deg, dtype=np.float64) / STEER_RATIO)
    return np.asarray(speed_mps, dtype=np.float64) * np.tan(road_wheel) / WHEELBASE_M


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 1e-12 else 0.0


def window_scores(state: np.ndarray, act_ext: np.ndarray, offset: int, *,
                  max_lag: int = LOOK_FRAMES, hz: float = HZ, min_state_std: float = 0.01,
                  min_action_std: float = 0.01) -> dict[str, float]:
    """Score one window.

    ``state`` is the observed yaw over the window (length T). ``act_ext`` is the action yaw over
    the window *plus* look-behind/look-ahead context; ``offset`` is where the window starts in
    it. Lag L compares state[t] with action[t + L].
    """
    state = np.asarray(state, dtype=np.float64)
    T = len(state)
    act = act_ext[offset:offset + T]
    s_std = float(np.nanstd(state)) if np.isfinite(state).any() else 0.0
    a_std = float(np.nanstd(act)) if np.isfinite(act).any() else 0.0
    measured = float(s_std > min_state_std or a_std > min_action_std)

    corr0 = _corr(state, act)
    if not np.isfinite(corr0):
        corr0 = 0.0
    best_r, best_lag = corr0, 0
    for lag in range(-max_lag, max_lag + 1):
        lo, hi = offset + lag, offset + lag + T
        a = np.full(T, np.nan)
        src_lo, src_hi = max(lo, 0), min(hi, len(act_ext))
        if src_hi - src_lo < T // 2:
            continue
        a[src_lo - lo:src_hi - lo] = act_ext[src_lo:src_hi]
        r = _corr(state, a)
        if np.isfinite(r) and r > best_r + 1e-9:
            best_r, best_lag = r, lag
    ok = np.isfinite(state) & np.isfinite(act)
    gain = 0.0
    if ok.sum() >= 5 and np.var(act[ok]) > 1e-12:
        gain = float(np.polyfit(act[ok], state[ok], 1)[0])
    return {"ego_corr": corr0, "ego_peak_corr": float(best_r), "ego_lag_s": best_lag / hz,
            "ego_gain": gain, "ego_state_std": s_std, "ego_action_std": a_std,
            "ego_measured": measured}


# ----------------------------------------------------------------------------- optical flow

DEFAULT_BAND = (0.15, 0.45, 0.20, 0.80)   # rows lo/hi, cols lo/hi as image fractions


def flow_yaw(frames: np.ndarray, *, band=DEFAULT_BAND, sign: float = 1.0,
             hz: float = HZ) -> np.ndarray:
    """Per-frame yaw proxy from horizontal optical flow in the far-field band.

    Far-field pixels (above the road, around the horizon) shift sideways almost only because the
    camera yaws; forward motion makes a symmetric expansion that the band median cancels.
    Returns an uncalibrated rate (pixels/s); ``ego_gain`` absorbs the focal-length scale. The
    first element is NaN (no previous frame). ``sign`` maps image direction to + = left turn.
    """
    import cv2  # lazy: plugin discovery must not need OpenCV

    frames = np.asarray(frames)
    n, h, w = frames.shape[:3]
    r0, r1 = int(band[0] * h), max(int(band[0] * h) + 2, int(band[1] * h))
    c0, c1 = int(band[2] * w), max(int(band[2] * w) + 2, int(band[3] * w))
    out = np.full(n, np.nan)
    prev = None
    for i in range(n):
        f = frames[i]
        if not np.isfinite(f.reshape(-1)[:1].astype(np.float64)).all():
            prev = None
            continue
        g = cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_RGB2GRAY) if f.ndim == 3 else f
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            out[i] = sign * float(np.median(fl[r0:r1, c0:c1, 0])) * hz
        prev = g
    return out


# ----------------------------------------------------------------------------- transforms

def _action_ext(batch_actions, before, after, i):
    """Action yaw over [lookbehind | window | lookahead] for batch row ``i``."""
    def yaw(a):
        a = np.asarray(a, dtype=np.float64)
        a = a[:, 0, :] if a.ndim == 3 else a          # (T, E=1, D) -> (T, D)
        return action_yaw(a[:, 0], a[:, 1])

    win = yaw(batch_actions[i])
    pre = yaw(before[i]) if before is not None and before[i] is not None else np.empty(0)
    post = yaw(after[i]) if after is not None and after[i] is not None else np.empty(0)
    return np.concatenate([pre, win, post]), len(pre)


class _EgoBase:
    ACTION_ROLE = "field:action"

    def __init__(self, max_lag_s: float = 1.5, min_state_std: float | None = None,
                 min_action_std: float = 0.01, flow_sign: float = 1.0,
                 band=DEFAULT_BAND):
        self.max_lag = int(round(max_lag_s * HZ))
        self.min_state_std = min_state_std
        self.min_action_std = min_action_std
        self.flow_sign = float(flow_sign)
        self.band = tuple(band)

    def _states(self, batch, ctx, n) -> list[np.ndarray]:  # pragma: no cover - abstract
        raise NotImplementedError

    def transform_batch(self, batch, ctx):
        a_tok = ctx.input_token(self.ACTION_ROLE)
        actions = batch[a_tok]
        n = len(actions)
        valid = list(ctx.valid_steps)
        before, after = ctx.before(a_tok), ctx.after(a_tok)
        states = self._states(batch, ctx, n)
        rows = []
        for i in range(n):
            T = int(valid[i])
            act_ext, off = _action_ext([np.asarray(actions[i])[:T]], [before[i]], [after[i]], 0)
            rows.append(window_scores(states[i][:T], act_ext, off, max_lag=self.max_lag,
                                      min_state_std=self._min_state_std(),
                                      min_action_std=self.min_action_std))
        return {k: np.array([r[k] for r in rows], dtype=np.float64) for k in OUTPUTS}

    def _min_state_std(self) -> float:
        return 0.01 if self.min_state_std is None else self.min_state_std


class EgoMotionIMU(_EgoBase):
    """Action yaw (CAN) vs IMU gyro yaw."""

    STATE_ROLE = "field:yaw_rate"

    def _states(self, batch, ctx, n):
        s = np.asarray(batch[ctx.input_token(self.STATE_ROLE)], dtype=np.float64)
        return [s[i].reshape(s.shape[1], -1)[:, 0] for i in range(n)]


class EgoMotionVideo(_EgoBase):
    """Action yaw (CAN) vs optical-flow yaw from the forward camera."""

    FRAMES_ROLE = "media:frame"

    def _min_state_std(self) -> float:
        # Flow yaw is in pixels/s, not rad/s: gate on the action side unless told otherwise.
        return float("inf") if self.min_state_std is None else self.min_state_std

    def _states(self, batch, ctx, n):
        # Kuration's local executor runs transforms serially (``workers`` only parallelizes
        # scoring), so fan the windows of a batch over threads; OpenCV releases the GIL.
        import os
        from concurrent.futures import ThreadPoolExecutor

        import cv2
        cv2.setNumThreads(1)
        frames = batch[ctx.input_token(self.FRAMES_ROLE)]
        threads = int(os.environ.get("KDRIVE_FLOW_THREADS", os.cpu_count() or 1))
        with ThreadPoolExecutor(max(1, min(threads, n))) as ex:
            return list(ex.map(lambda i: flow_yaw(np.asarray(frames[i]), band=self.band,
                                                  sign=self.flow_sign), range(n)))
