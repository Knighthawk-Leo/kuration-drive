"""``drive/comma2k19`` input adapter and the memmap frame provider.

The adapter turns one segment into canonical Kuration ``Tick``s, one per video frame. It is
file-backed (one source = one ``.npz`` written by ``ingest``, or a raw comma2k19 segment
folder), so unlike in-memory ``input(rows)`` it works with ``.options(workers=N)``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import events as ev
from .comma import load_npz, read_folder
from .schema import EVENT_FIELDS, FRAME_SHAPE

# Used only for raw folders read without frozen thresholds (a quick look, not experiments).
DEFAULT_EVENT_THRESHOLDS = {"curve_yaw_rad_s": 0.03, "lane_pulse_rad_s": 0.02,
                            "brake_mps2": -2.0, "lane_window_s": 3.0,
                            "lane_max_heading_deg": 3.0}


class Comma2k19Adapter:
    """Ticks for one comma2k19 segment (prepared ``.npz`` or raw folder)."""

    def __init__(self, schema, event_thresholds: dict | None = None):
        self.schema = schema
        self.event_thresholds = event_thresholds

    @staticmethod
    def detect_source(uri: str) -> int:
        p = Path(uri)
        if p.suffix == ".npz":
            return 10
        return 60 if (p / "global_pose" / "frame_times").exists() else 0

    def _load(self, uri: str):
        p = Path(uri)
        if p.suffix == ".npz":
            seg, extra = load_npz(p)
            if all(f in extra for f in EVENT_FIELDS):
                return seg, {f: extra[f] for f in EVENT_FIELDS}
        else:
            seg = read_folder(p)
        return seg, ev.flags(seg, self.event_thresholds or DEFAULT_EVENT_THRESHOLDS)

    def ticks(self, source_uri: str):
        from kuration import Tick

        seg, flags = self._load(source_uri)
        yaw_abs = np.abs(seg.yaw_rate)
        for i in range(len(seg)):
            car = {"action": (float(seg.steer_deg[i]), float(seg.speed_mps[i])),
                   "yaw_rate": float(seg.yaw_rate[i]), "yaw_abs": float(yaw_abs[i])}
            car.update({f: float(flags[f][i]) for f in EVENT_FIELDS})
            yield Tick(time=float(i), entities={"car": car})


def make_adapter(schema=None, **kw):
    from .schema import schema as default_schema
    return Comma2k19Adapter(schema or default_schema(), **kw)


class NpyFrameProvider:
    """Kuration ``MediaProvider`` over a decoded ``(N, H, W, 3)`` uint8 ``.npy`` frame cache.

    Decoding HEVC once into a memmap is much faster than seeking an MP4 for every overlapping
    window, and the training loader reads the same file.
    """

    capabilities = {"streaming": True, "variable_frame_rate": False, "seeking": True}

    def __init__(self, fps: float = 20.0):
        self.fps = fps
        self._open: dict[str, np.ndarray] = {}

    def _arr(self, uri: str) -> np.ndarray:
        if uri not in self._open:
            self._open[uri] = np.load(uri, mmap_mode="r")
        return self._open[uri]

    def probe(self, uri):
        from kuration import VideoMetadata
        a = self._arr(uri)
        return VideoMetadata(uri, int(a.shape[2]), int(a.shape[1]), int(a.shape[0]),
                             a.shape[0] / self.fps, self.fps, codec="npy-rgb24")

    def iter_refs(self, uri, *, source_id=None):
        from kuration import FrameRef
        for i in range(self._arr(uri).shape[0]):
            yield FrameRef(uri, source_id or uri, i, i / self.fps)

    def decode_batch(self, refs):
        if not refs:
            return np.zeros((0, *FRAME_SHAPE), dtype=np.uint8)
        return np.stack([np.asarray(self._arr(r.uri)[r.frame_index]) for r in refs])

    def __getstate__(self):  # memmaps are reopened lazily in worker processes
        return {"fps": self.fps, "_open": {}}
