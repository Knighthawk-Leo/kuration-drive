"""The Kuration ``SchemaSpec`` for aligned comma2k19 driving segments."""
from __future__ import annotations

from .comma import HZ

FRAME_SHAPE = (120, 160, 3)
ACTION_DIMS = ["steer_deg", "speed_mps"]
EVENT_FIELDS = ("curve", "lane_change", "hard_brake")


def schema_dict(video: bool = False) -> dict:
    d = {
        "name": "comma2k19-drive",
        "sample_hz": HZ,
        "fields": {
            # what the driver did (CAN) -- the "action" of an action-conditioned model
            "action": {"kind": "vector", "dims": ACTION_DIMS},
            # what the car did (IMU), independent of the CAN logs
            "yaw_rate": {"kind": "scalar"},
            "yaw_abs": {"kind": "scalar"},
            **{f: {"kind": "scalar"} for f in EVENT_FIELDS},
        },
    }
    if video:
        d["media"] = {"frame": {
            "kind": "video-frame", "dtype": "uint8", "shape": list(FRAME_SHAPE),
            "layout": "HWC", "color_space": "RGB", "timing": "frame_index",
            "capabilities": {"seeking": True, "variable_frame_rate": False, "streaming": True},
        }}
    return d


def schema(video: bool = False):
    from kuration import SchemaSpec
    return SchemaSpec.from_dict(schema_dict(video))
