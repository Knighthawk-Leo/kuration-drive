"""Node agent: one per host. Starts a worker container per job, whenever there is capacity.

Every TICK seconds:
  1. reap finished worker containers (save logs; a crash without a report -> bounded retry)
  2. heartbeat: capacity and running workers -> Redis ``nodes:<name>`` (TTL)
  3. while a CPU slot and enough free memory are available, pop a job id from each served queue,
     enforce the owner's concurrency quota, claim it atomically and ``docker run`` a worker
GPU hosts run the same agent with ``AGENT_QUEUES=gpu`` and the CUDA worker image.
"""
from __future__ import annotations

import json
import logging
import time

from sqlalchemy import func, select

from . import config, queue, storage
from .db import Job, init_db, session

TICK = 1.0
log = logging.getLogger("kdrive.agent")


def mem_available_gb() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return 1e9


def write_as_worker(path, data: bytes) -> None:
    """The agent runs as root (Docker socket); anything it creates under storage/ must stay
    writable by the workers, which run as the host user."""
    import os
    path.write_bytes(data)
    uid, gid = int(config.WORKER_UID), int(config.WORKER_GID)
    p = path
    while p != config.STORAGE_ROOT.parent and str(p).startswith(str(config.STORAGE_ROOT)):
        try:
            os.chown(p, uid, gid)
        except PermissionError:
            break
        p = p.parent


class Agent:
    def __init__(self, docker_client=None):
        import docker
        self.docker = docker_client or docker.from_env()
        self.node = config.NODE_NAME
        self.slots = config.CPU_SLOTS
        self.running: dict[str, int] = {}     # container id -> job id
        self.started = time.time()

    # ---------------------------------------------------------------- containers
    def _workers(self):
        return self.docker.containers.list(all=True, filters={"label": f"kdrive.node={self.node}"})

    def reap(self) -> None:
        live: dict[str, int] = {}
        for c in self._workers():
            job_id = int(c.labels["kdrive.job"])
            if c.status not in {"exited", "dead"}:
                live[c.id] = job_id
                continue
            code = c.attrs.get("State", {}).get("ExitCode", -1)
            owner = int(c.labels.get("kdrive.user", 0))
            try:
                write_as_worker(storage.log_path(owner, job_id), c.logs(stdout=True, stderr=True))
            except Exception:  # logs are a convenience
                log.exception("could not save log of job %s", job_id)
            c.remove(force=True)
            with session() as s:
                status = s.get(Job, job_id).status
            if status not in queue.DONE_STATES:
                queue.requeue(job_id, f"worker exited with code {code} without reporting")
            log.info("reaped job %s (exit %s, %s)", job_id, code, status)
        self.running = live      # rebuilt from Docker each tick, so a lost container frees its slot

    def heartbeat(self) -> None:
        r = queue.redis()
        key = config.NODE_KEY.format(self.node)
        r.hset(key, mapping={"node": self.node, "queues": ",".join(config.QUEUES),
                             "slots": self.slots, "running": len(self.running),
                             "mem_free_gb": round(mem_available_gb(), 2),
                             "jobs": json.dumps(sorted(self.running.values())),
                             "since": int(self.started), "ts": int(time.time())})
        r.expire(key, 10)

    def _owner_running(self, owner_id: int) -> int:
        with session() as s:
            return s.scalar(select(func.count()).select_from(Job).where(
                Job.owner_id == owner_id, Job.status.in_(["claimed", "running"]))) or 0

    def schedule(self) -> None:
        r = queue.redis()
        for q in config.QUEUES:
            key = config.QUEUE_KEY.format(q)
            deferred = []
            while len(self.running) < self.slots and mem_available_gb() > config.MIN_FREE_MEM_GB:
                raw = r.lpop(key)
                if raw is None:
                    break
                job_id = int(raw)
                with session() as s:
                    job = s.get(Job, job_id)
                if job is None or job.status != "queued":
                    continue
                if self._owner_running(job.owner_id) >= config.USER_QUOTA:
                    deferred.append(job_id)      # fair share: let other users' jobs through
                    continue
                job = queue.claim(job_id, self.node)
                if job is None:
                    continue
                self.start(job, gpu=(q == "gpu"))
            for job_id in deferred:
                r.rpush(key, job_id)

    def start(self, job: Job, gpu: bool) -> None:
        import docker
        image = config.WORKER_IMAGE_GPU if gpu else config.WORKER_IMAGE_CPU
        kw = {}
        if gpu:
            kw["device_requests"] = [docker.types.DeviceRequest(count=-1, capabilities=[["gpu"]])]
        c = self.docker.containers.run(
            image, ["python", "-m", "kplatform.worker", str(job.id)],
            detach=True, working_dir="/workspace",
            volumes={config.HOST_REPO: {"bind": "/workspace", "mode": "rw"}},
            environment={"DATABASE_URL": config.DATABASE_URL, "REDIS_URL": config.REDIS_URL,
                         "STORAGE_ROOT": str(config.STORAGE_ROOT), "JWT_SECRET": config.JWT_SECRET,
                         "FERNET_KEY": config.FERNET_KEY, "PYTHONPATH": "/workspace/src",
                         "KDRIVE_FLOW_THREADS": str(max(1, int(job.cpus))),
                         "HOME": "/tmp", "MPLCONFIGDIR": "/tmp/mpl", "USER": "kdrive",
                         "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor"},
            network=config.DOCKER_NETWORK, user=f"{config.WORKER_UID}:{config.WORKER_GID}",
            nano_cpus=int(job.cpus * 1e9), mem_limit=f"{max(job.mem_gb, 0.5)}g", shm_size="1g",
            labels={"kdrive.node": self.node, "kdrive.job": str(job.id),
                    "kdrive.user": str(job.owner_id), "kdrive.type": job.type},
            name=f"kdrive-job-{job.id}-a{job.attempts}", **kw)
        self.running[c.id] = job.id
        queue.set_state(job.id, container=c.id[:12], message=f"started on {self.node}")
        log.info("started job %s (%s) as %s", job.id, job.type, c.name)

    def recover(self) -> None:
        """After a restart: jobs this node claimed but never started go back to the queue."""
        live = {int(c.labels["kdrive.job"]) for c in self._workers()}
        with session() as s:
            stale = s.scalars(select(Job.id).where(Job.node == self.node,
                                                   Job.status.in_(["claimed", "running"]))).all()
        for job_id in stale:
            if job_id not in live:
                queue.requeue(job_id, "agent restarted")

    def loop(self) -> None:
        self.recover()
        log.info("agent %s serving %s with %s slots", self.node, config.QUEUES, self.slots)
        while True:
            try:
                self.reap()
                self.schedule()
                self.heartbeat()
            except Exception:
                log.exception("agent tick failed")
            time.sleep(TICK)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not config.HOST_REPO:
        raise SystemExit("HOST_REPO must be the host path of the repo (it is mounted into workers)")
    for _ in range(30):                     # wait for postgres on first start
        try:
            init_db()
            break
        except Exception:
            time.sleep(1)
    Agent().loop()


if __name__ == "__main__":
    main()
