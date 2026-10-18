"""Per-user file layout under STORAGE_ROOT (a bind mount today; swap for MinIO with more hosts).

storage/users/<uid>/sources/<sid>/   a kdrive "run dir": segments/, frames/, faulty/, previews/
storage/users/<uid>/datasets/<did>/  shards/, manifest.parquet, datasheet.{json,md}
storage/users/<uid>/models/<mid>/    uploaded weights, config, metrics, model card
storage/users/<uid>/bundles/         training bundles for the GPU host
storage/users/<uid>/uploads/         files uploaded as sources (comma2k19 zip or demo parquet)
storage/users/<uid>/logs/<job>.log   worker container logs
"""
from __future__ import annotations

from pathlib import Path

from . import config


def user_root(uid: int) -> Path:
    return config.STORAGE_ROOT / "users" / str(uid)


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def source_dir(uid: int, sid: int) -> Path:
    d = _mk(user_root(uid) / "sources" / str(sid))
    for sub in ("segments", "frames", "faulty", "previews"):
        _mk(d / sub)
    return d


def dataset_dir(uid: int, did: int) -> Path:
    return _mk(user_root(uid) / "datasets" / str(did))


def model_dir(uid: int, mid: int) -> Path:
    return _mk(user_root(uid) / "models" / str(mid))


def bundle_dir(uid: int) -> Path:
    return _mk(user_root(uid) / "bundles")


def upload_dir(uid: int) -> Path:
    return _mk(user_root(uid) / "uploads")


def log_path(uid: int, job_id: int) -> Path:
    return _mk(user_root(uid) / "logs") / f"{job_id}.log"


def owned(uid: int, path: str | Path) -> Path:
    """Resolve ``path`` and refuse anything outside the user's own storage."""
    p = Path(path).resolve()
    root = user_root(uid).resolve()
    if root != p and root not in p.parents:
        raise PermissionError("path outside user storage")
    return p
