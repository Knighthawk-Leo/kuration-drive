"""Jobs: Postgres holds state and dependencies, Redis holds the ready queue and live events.

Lifecycle: waiting (deps pending) -> queued (id pushed to kq:<queue>) -> claimed (an agent took it)
-> running (worker started) -> done | failed | cancelled. Finishing a job releases dependents whose
deps are all done; failing one fails its dependents. Every transition is published to the
owner's ``events:<user>`` channel, which the API forwards to that user's WebSockets.
"""
from __future__ import annotations

import json
from typing import Iterable

from sqlalchemy import select, update

from . import config
from .db import Job, now, session

DONE_STATES = {"done", "failed", "cancelled"}
_redis = None


def redis():
    global _redis
    if _redis is None:
        import redis as r
        _redis = r.Redis.from_url(config.REDIS_URL, decode_responses=True)
    return _redis


def set_redis(client) -> None:
    """Tests inject an in-memory stand-in."""
    global _redis
    _redis = client


def publish(owner_id: int, kind: str, payload: dict) -> None:
    try:
        redis().publish(config.EVENTS_KEY.format(owner_id),
                        json.dumps({"type": kind, **payload}, default=str))
    except Exception:  # live updates are best-effort; state is in Postgres
        pass


def job_event(job: Job) -> None:
    publish(job.owner_id, "job", {"job": {k: job.to_dict()[k] for k in (
        "id", "type", "status", "progress", "message", "node", "parent_id", "queue",
        "created_at", "started_at", "finished_at", "params")}})


def create(s, owner_id: int, type_: str, params: dict | None = None, *, queue: str = "cpu",
           cpus: float = 1.0, mem_gb: float = 2.0, deps: Iterable[int] = (),
           parent_id: int | None = None) -> Job:
    deps = list(deps)
    job = Job(owner_id=owner_id, type=type_, params=params or {}, queue=queue, cpus=cpus,
              mem_gb=mem_gb, deps=deps, parent_id=parent_id,
              status="waiting" if deps else "queued")
    s.add(job)
    s.flush()
    return job


def dispatch(jobs: Iterable[Job]) -> None:
    """Push queued jobs to Redis. Call *after* the creating transaction committed."""
    for j in jobs:
        if j.status == "queued":
            redis().rpush(config.QUEUE_KEY.format(j.queue), j.id)
        job_event(j)


def claim(job_id: int, node: str) -> Job | None:
    """Atomically move queued -> claimed; None if someone else got it or it was cancelled."""
    with session() as s:
        n = s.execute(update(Job).where(Job.id == job_id, Job.status == "queued")
                      .values(status="claimed", node=node)).rowcount
        if n != 1:
            return None
        job = s.get(Job, job_id)
    job_event(job)
    return job


def set_state(job_id: int, **values) -> Job:
    with session() as s:
        job = s.get(Job, job_id)
        for k, v in values.items():
            setattr(job, k, v)
    job_event(job)
    return job


def finish(job_id: int, ok: bool, message: str = "") -> None:
    """Mark a job done/failed and release (or fail) its dependents."""
    released, failed = [], []
    with session() as s:
        job = s.get(Job, job_id)
        if job.status in DONE_STATES:
            return
        job.status = "done" if ok else "failed"
        job.progress = 1.0 if ok else job.progress
        job.message = message or job.message
        job.finished_at = now()
        s.flush()
        dependents = [w for w in s.scalars(select(Job).where(Job.owner_id == job.owner_id,
                                                             Job.status == "waiting")).all()
                      if job_id in (w.deps or [])]
        dep_ids = {d for w in dependents for d in w.deps}
        states = dict(s.execute(select(Job.id, Job.status).where(Job.id.in_(dep_ids))).all()) \
            if dep_ids else {}
        for w in dependents:
            if not ok:
                w.status, w.message, w.finished_at = "failed", f"upstream job {job_id} failed", now()
                failed.append(w)
            elif all(states.get(d) == "done" for d in w.deps):
                # guarded update: two dependencies finishing at once must not double-queue
                if s.execute(update(Job).where(Job.id == w.id, Job.status == "waiting")
                             .values(status="queued")).rowcount == 1:
                    w.status = "queued"
                    released.append(w)
        s.flush()
        snapshot = [job] + released + failed
    for j in snapshot:
        job_event(j)
    dispatch(released)
    for f in failed:          # cascade further down the DAG
        finish_cascade(f.id)


def finish_cascade(job_id: int) -> None:
    with session() as s:
        job = s.get(Job, job_id)
        downstream = [w for w in s.scalars(select(Job).where(Job.owner_id == job.owner_id,
                                                             Job.status == "waiting")).all()
                      if job_id in (w.deps or [])]
        for w in downstream:
            w.status, w.message, w.finished_at = "failed", f"upstream job {job_id} failed", now()
    for w in downstream:
        job_event(w)
        finish_cascade(w.id)


def cancel(job_id: int, owner_id: int) -> bool:
    with session() as s:
        n = s.execute(update(Job).where(Job.id == job_id, Job.owner_id == owner_id,
                                        Job.status.in_(["waiting", "queued"]))
                      .values(status="cancelled", finished_at=now())).rowcount
    if n:
        finish_cascade(job_id)
        with session() as s:
            job_event(s.get(Job, job_id))
    return bool(n)


def requeue(job_id: int, reason: str, max_attempts: int = 3) -> None:
    """A worker died without reporting: retry (bounded) or fail."""
    with session() as s:
        job = s.get(Job, job_id)
        if job.status in DONE_STATES:
            return
        if job.attempts >= max_attempts:
            ok = False
        else:
            job.status, job.node, job.container, job.message = "queued", None, None, reason
            ok = True
    if ok:
        dispatch([job])
    else:
        finish(job_id, False, f"{reason} (gave up after {max_attempts} attempts)")
