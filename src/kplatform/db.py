"""Postgres schema (SQLAlchemy 2.0). Every user-owned row carries ``owner_id``; the API scopes by it.

Portable types only (JSON, no arrays), so tests can run on SQLite.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from contextlib import contextmanager

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text,
                        create_engine)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from . import config


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Base(DeclarativeBase):
    def to_dict(self) -> dict:
        out = {}
        for c in self.__table__.columns:
            v = getattr(self, c.name)
            out[c.name] = v.isoformat() if isinstance(v, dt.datetime) else v
        return out


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(200))
    hf_token_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)


class Source(Base):
    """A collection of recordings the user added (demo parquet, a chunk zip, ...)."""
    __tablename__ = "sources"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    kind: Mapped[str] = mapped_column(String(40))            # comma2k19-parquet | comma2k19-zip
    uri: Mapped[str] = mapped_column(Text)
    options: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="queued")
    video: Mapped[bool] = mapped_column(Boolean, default=False)
    stats: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)


class Segment(Base):
    """One recording (one minute for comma2k19) with its health verdict."""
    __tablename__ = "segments"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), index=True)
    external_id: Mapped[str] = mapped_column(String(200))     # comma "<dongle>|<route>/<seg>"
    safe_id: Mapped[str] = mapped_column(String(200))
    vehicle: Mapped[str] = mapped_column(String(80))
    route: Mapped[str] = mapped_column(String(200))
    recorded_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    locator: Mapped[str] = mapped_column(Text, default="")    # zip prefix / parquet file
    split: Mapped[str] = mapped_column(String(10), default="pool")
    status: Mapped[str] = mapped_column(String(20), default="pending")
    n_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    has_video: Mapped[bool] = mapped_column(Boolean, default=False)
    verdict: Mapped[str | None] = mapped_column(String(20), nullable=True)
    cause: Mapped[str | None] = mapped_column(String(40), nullable=True)
    cause_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    median_corr: Mapped[float | None] = mapped_column(Float, nullable=True)
    median_lag_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_measured: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_windows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stats: Mapped[dict] = mapped_column(JSON, default=dict)


class Window(Base):
    """One scored 2 s window; ``variant`` is "clean" or an injected fault type (bench)."""
    __tablename__ = "windows"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(Integer, index=True)
    source_id: Mapped[int] = mapped_column(Integer, index=True)
    segment_id: Mapped[int] = mapped_column(ForeignKey("segments.id", ondelete="CASCADE"))
    variant: Mapped[str] = mapped_column(String(20), default="clean")
    start: Mapped[int] = mapped_column(Integer)
    end: Mapped[int] = mapped_column(Integer)
    ego_corr: Mapped[float] = mapped_column(Float)
    ego_peak_corr: Mapped[float] = mapped_column(Float)
    ego_lag_s: Mapped[float] = mapped_column(Float)
    ego_gain: Mapped[float] = mapped_column(Float)
    ego_state_std: Mapped[float] = mapped_column(Float)
    ego_action_std: Mapped[float] = mapped_column(Float)
    ego_measured: Mapped[float] = mapped_column(Float)
    curve_rate: Mapped[float] = mapped_column(Float)
    lane_rate: Mapped[float] = mapped_column(Float)
    brake_rate: Mapped[float] = mapped_column(Float)
    yaw_abs_mean: Mapped[float] = mapped_column(Float)

    __table_args__ = (Index("ix_windows_source_variant", "source_id", "variant"),
                      Index("ix_windows_segment", "segment_id"))


class Calibration(Base):
    __tablename__ = "calibrations"
    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), index=True)
    kind: Mapped[str] = mapped_column(String(30))            # events | flow | thresholds
    params: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)


class Recipe(Base):
    __tablename__ = "recipes"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String(80))
    spec: Mapped[dict] = mapped_column(JSON)
    version: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"))
    recipe_id: Mapped[int] = mapped_column(ForeignKey("recipes.id"))
    name: Mapped[str] = mapped_column(String(120))
    recipe_snapshot: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="queued")
    n_windows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    composition: Mapped[dict] = mapped_column(JSON, default=dict)
    datasheet: Mapped[dict] = mapped_column(JSON, default=dict)
    path: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)


class Model(Base):
    __tablename__ = "models"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    dataset_id: Mapped[int | None] = mapped_column(ForeignKey("datasets.id"), nullable=True)
    name: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(20), default="uploaded")
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    path: Mapped[str | None] = mapped_column(Text, nullable=True)
    hf_repo: Mapped[str | None] = mapped_column(String(200), nullable=True)
    hf_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    type: Mapped[str] = mapped_column(String(40))
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    queue: Mapped[str] = mapped_column(String(10), default="cpu")      # cpu | gpu
    cpus: Mapped[float] = mapped_column(Float, default=1.0)
    mem_gb: Mapped[float] = mapped_column(Float, default=2.0)
    deps: Mapped[list] = mapped_column(JSON, default=list)
    parent_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    # waiting -> queued -> claimed -> running -> done | failed | cancelled
    status: Mapped[str] = mapped_column(String(12), default="waiting", index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")
    node: Mapped[str | None] = mapped_column(String(120), nullable=True)
    container: Mapped[str | None] = mapped_column(String(80), nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)
    started_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True),
                                                           nullable=True)


_engine = None
_Session = None


def finite(x):
    """JSON has no NaN/Infinity (and Postgres refuses them): store them as null."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x


def _json_dumps(value) -> str:
    return json.dumps(finite(value), default=str)


def engine(url: str | None = None):
    global _engine, _Session
    if _engine is None or url:
        _engine = create_engine(url or config.DATABASE_URL, pool_pre_ping=True, future=True,
                                json_serializer=_json_dumps)
        _Session = sessionmaker(_engine, expire_on_commit=False, future=True)
    return _engine


def init_db(url: str | None = None) -> None:
    Base.metadata.create_all(engine(url))


@contextmanager
def session():
    engine()
    s = _Session()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()
