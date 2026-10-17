"""Read comma2k19 segments from any of their three layouts and align them to the video clock.

Layouts:
  * folder      ``<dongle>|<route>/<seg>/processed_log/CAN/steering_angle/{t,value}`` ...
  * zip member  the same paths inside ``Chunk_N.zip`` (local file or HTTP range reads)
  * demo parquet one row per segment; arrays flattened into ``log.processed_log__CAN__...``

Every signal carries its own boot-time ``t``; ``global_pose/frame_times`` has one timestamp per
video frame and is the master clock, so alignment is ``np.interp(frame_times, t, value)``.
"""
from __future__ import annotations

import io
import posixpath
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

HZ = 20.0
# Folder/zip relative paths of the arrays we use.
PATHS = {
    "frame_times": "global_pose/frame_times",
    "steer_t": "processed_log/CAN/steering_angle/t",
    "steer_v": "processed_log/CAN/steering_angle/value",
    "speed_t": "processed_log/CAN/speed/t",
    "speed_v": "processed_log/CAN/speed/value",
    "gyro_t": "processed_log/IMU/gyro/t",
    "gyro_v": "processed_log/IMU/gyro/value",
    "positions": "global_pose/frame_positions",
}
# Demo-parquet column for each key: the same path, flattened with "__".
PARQUET_COLS = {k: v.replace("global_pose/", "global_pose__").replace("/", "__")
                for k, v in PATHS.items()}


@dataclass
class Segment:
    """One minute of driving, every signal sampled once per video frame (20 Hz)."""

    segment_id: str            # "<dongle>|<route_time>/<seg>" exactly as comma names it
    t: np.ndarray              # frame_times, boot seconds
    steer_deg: np.ndarray      # CAN steering-wheel angle, degrees, + = left
    speed_mps: np.ndarray      # CAN speed
    yaw_rate: np.ndarray       # IMU yaw rate, rad/s, + = left (independent of the CAN logs)
    accel_long: np.ndarray     # d(speed)/dt, smoothed over 0.5 s
    positions: np.ndarray | None = None   # ECEF, per frame (SLAM ground truth)
    preview_png: bytes | None = None
    meta: dict = field(default_factory=dict)

    @property
    def route(self) -> str:
        return self.segment_id.rsplit("/", 1)[0]

    @property
    def safe_id(self) -> str:
        return safe_id(self.segment_id)

    def __len__(self) -> int:
        return len(self.t)

    def trimmed(self, n: int) -> "Segment":
        """First ``n`` frames (to match a decoded video that came up a few frames short)."""
        cut = {k: getattr(self, k)[:n] for k in ("t", "steer_deg", "speed_mps", "yaw_rate",
                                                  "accel_long")}
        pos = None if self.positions is None else self.positions[:n]
        return Segment(self.segment_id, positions=pos, preview_png=self.preview_png,
                       meta=dict(self.meta), **cut)


def safe_id(segment_id: str) -> str:
    """Filesystem-safe id: ``b0c9...|2018-07-27--06-03-57/10`` -> ``b0c9...__2018-07-27--06-03-57__10``."""
    return segment_id.replace("|", "__").replace("/", "__")


def route_of(sid_or_safe: str) -> str:
    """Route key for either id spelling (used for leakage-free splits)."""
    if "|" in sid_or_safe:
        return sid_or_safe.rsplit("/", 1)[0].replace("|", "__")
    return sid_or_safe.rsplit("__", 1)[0]


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    k = np.ones(n) / n
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def align(segment_id: str, raw: dict, preview_png: bytes | None = None) -> Segment:
    """Interpolate raw ``{key: array}`` logs (keys from ``PATHS``) onto ``frame_times``."""
    ft = np.asarray(raw["frame_times"], dtype=np.float64).reshape(-1)

    def on_frames(tk: str, vk: str, col: int | None = None) -> np.ndarray:
        t = np.asarray(raw[tk], dtype=np.float64).reshape(-1)
        v = np.asarray(raw[vk], dtype=np.float64)
        if v.ndim > 1:
            v = v[:, col or 0]
        order = np.argsort(t, kind="stable")
        return np.interp(ft, t[order], v[order])

    steer = on_frames("steer_t", "steer_v")
    speed = on_frames("speed_t", "speed_v")
    # IMU frame is (forward, right, down): turning left is negative rotation about "down".
    # Verified on all 64 demo segments: corr(speed*steer, -gyro_z) = +0.93.
    yaw = -on_frames("gyro_t", "gyro_v", col=2)
    accel = _smooth(np.gradient(_smooth(speed, 5), ft), int(HZ // 2))
    pos = raw.get("positions")
    pos = None if pos is None else np.asarray(pos, dtype=np.float64)
    return Segment(segment_id, ft, steer, speed, yaw, accel, pos, preview_png)


# ----------------------------------------------------------------------------- readers

def _npy(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


def read_folder(path: str | Path, segment_id: str | None = None) -> Segment:
    """Read an unzipped ``.../<dongle>|<route>/<seg>/`` folder."""
    path = Path(path)
    sid = segment_id or f"{path.parent.name}/{path.name}"
    raw = {k: np.load(path / rel, allow_pickle=False)
           for k, rel in PATHS.items() if (path / rel).exists()}
    preview = (path / "preview.png").read_bytes() if (path / "preview.png").exists() else None
    return align(sid, raw, preview)


def zip_segments(zf: zipfile.ZipFile) -> list[str]:
    """Segment folders inside a chunk zip that have both video and frame times."""
    names = set(zf.namelist())
    return sorted(n.rsplit("/", 1)[0] for n in names
                  if n.endswith("/video.hevc")
                  and posixpath.join(n.rsplit("/", 1)[0], PATHS["frame_times"]) in names)


def read_zip_member(zf: zipfile.ZipFile, prefix: str) -> Segment:
    """Read one segment (``Chunk_1/<dongle>|<route>/<seg>``) from an open chunk zip."""
    parts = prefix.rstrip("/").split("/")
    sid = f"{parts[-2]}/{parts[-1]}"
    raw = {}
    for k, rel in PATHS.items():
        try:
            raw[k] = _npy(zf.read(f"{prefix}/{rel}"))
        except KeyError:
            if k != "positions":
                raise
    try:
        preview = zf.read(f"{prefix}/preview.png")
    except KeyError:
        preview = None
    return align(sid, raw, preview)


def iter_parquet(path: str | Path) -> Iterator[Segment]:
    """Yield every segment of a comma2k19 demo parquet file (logs only, no video)."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["segment_id", "preview", "log"])
    for i in range(table.num_rows):
        sid = table["segment_id"][i].as_py()
        log = table["log"][i].as_py()
        raw = {k: np.asarray(log[c]) for k, c in PARQUET_COLS.items() if log.get(c) is not None}
        preview = (table["preview"][i].as_py() or {}).get("bytes")
        yield align(sid, raw, preview)


# ----------------------------------------------------------------------------- npz cache

def save_npz(seg: Segment, path: str | Path, **extra) -> None:
    """Persist an aligned segment; ``extra`` arrays (fault label, events) ride along."""
    arrays = {"t": seg.t, "steer_deg": seg.steer_deg, "speed_mps": seg.speed_mps,
              "yaw_rate": seg.yaw_rate, "accel_long": seg.accel_long,
              "segment_id": np.array(seg.segment_id)}
    if seg.positions is not None:
        arrays["positions"] = seg.positions
    arrays.update(extra)
    np.savez(path, **arrays)


def load_npz(path: str | Path) -> tuple[Segment, dict]:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    seg = Segment(str(d.pop("segment_id")), d.pop("t"), d.pop("steer_deg"), d.pop("speed_mps"),
                  d.pop("yaw_rate"), d.pop("accel_long"), d.pop("positions", None))
    return seg, d
