"""``python -m kplatform.worker <job_id>``: run exactly one job, report, exit.

Started in its own container by a node agent. Exit code 0 = handled (done *or* cleanly
failed); anything else means the worker crashed and the agent decides whether to retry.
"""
from __future__ import annotations

import sys
import traceback

from . import queue, tasks
from .db import Job, now, session


def run(job_id: int) -> int:
    with session() as s:
        job = s.get(Job, job_id)
        if job is None or job.status not in {"claimed", "queued"}:
            print(f"job {job_id} is not runnable (status {getattr(job, 'status', None)})")
            return 0
        job.status, job.started_at, job.attempts = "running", now(), job.attempts + 1
    queue.job_event(job)
    handler = tasks.HANDLERS.get(job.type)
    try:
        if handler is None:
            raise ValueError(f"no handler for job type {job.type!r}")
        handler(tasks.Ctx(job))
    except Exception as e:  # report the failure on the job; the container still exits 0
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        msg = f"{type(e).__name__}: {e}"
        tasks.on_failure(job, tb)
        queue.finish(job_id, False, msg[:1000])
        return 0
    queue.finish(job_id, True, "")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(int(sys.argv[1])))
