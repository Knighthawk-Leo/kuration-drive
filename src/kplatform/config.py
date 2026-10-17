"""Environment-driven settings shared by api, agent and worker."""
from __future__ import annotations

import os
from pathlib import Path


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


DATABASE_URL = env("DATABASE_URL", "postgresql+psycopg://kdrive:kdrive@postgres:5432/kdrive")
REDIS_URL = env("REDIS_URL", "redis://redis:6379/0")
STORAGE_ROOT = Path(env("STORAGE_ROOT", "/workspace/storage"))
REPO_ROOT = Path(env("KDRIVE_ROOT", str(Path(__file__).resolve().parents[2])))

JWT_SECRET = env("JWT_SECRET", "dev-only-change-me-this-is-32-bytes-long")
JWT_TTL_S = int(env("JWT_TTL_S", str(7 * 24 * 3600)))
FERNET_KEY = env("FERNET_KEY", "")      # encrypts stored HF tokens; generated in dev if empty

# agent / scheduling
NODE_NAME = env("NODE_NAME", os.uname().nodename)
WORKER_IMAGE_CPU = env("WORKER_IMAGE_CPU", "kdrive-worker:cpu")
WORKER_IMAGE_GPU = env("WORKER_IMAGE_GPU", "kdrive-worker:cuda")
HOST_REPO = env("HOST_REPO", "")        # host path of the repo, mounted into workers
DOCKER_NETWORK = env("DOCKER_NETWORK", "kuration-drive_default")
CPU_SLOTS = int(env("CPU_SLOTS", str(max(1, (os.cpu_count() or 2) // 2))))
MIN_FREE_MEM_GB = float(env("MIN_FREE_MEM_GB", "1.5"))
USER_QUOTA = int(env("USER_QUOTA", "4"))     # concurrent jobs per user
WORKER_UID = env("WORKER_UID", "1000")
WORKER_GID = env("WORKER_GID", "1000")
QUEUES = [q for q in env("AGENT_QUEUES", "cpu").split(",") if q]

QUEUE_KEY = "kq:{}"           # Redis list of job ids per resource class
EVENTS_KEY = "events:{}"      # Redis pub/sub channel per user
NODE_KEY = "nodes:{}"         # Redis hash per node, with a TTL heartbeat
