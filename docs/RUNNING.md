# Running kuration-drive

## The platform (laptop, CPU)

```bash
docker compose --profile build build     # api, agent and worker images (once; again only for new dependencies)
docker compose up -d                     # postgres, redis, api, agent
open http://localhost:8000
```

| Container | Role |
|---|---|
| `api` | FastAPI: login (JWT cookie), REST, live updates over WebSocket, recipe preview |
| `postgres` | users, sources, recordings with verdicts and causes, scored windows, recipes, datasets, models, jobs |
| `redis` | job queues, per-user live event channels, node heartbeats |
| `agent` | starts one `kdrive-worker` container per job when capacity allows |

All code is bind-mounted, so edits apply without rebuilding.

## The CLI pipeline

```bash
docker compose run --rm dev make demo       # 64 real recordings, logs only, ~2 min
docker compose run --rm dev make sample     # 12 video recordings from the remote zip (~450 MB)
docker compose run --rm dev make test       # unit, pipeline and platform tests
```

Without Docker (what `run.yaml` does): `pip install -r requirements.txt && python src/main.py demo`.

## The A6000 server (GPU work, separate compose file)

```bash
export UID; export GID=$(id -g)
G="-f docker-compose.gpu.yml"
docker compose $G build
docker compose $G run --rm dev make server-download              # Chunk_1.zip, 8.7 GB
docker compose $G run --rm dev make server-all GPUS=4 PER_GPU=2  # decode, score, arms, 12 training runs
docker compose $G run --rm dev make server-pack                  # results bundle for the laptop UI
```

The GPU needs the NVIDIA Container Toolkit on the host; the launcher refuses to start if torch can't see a GPU. Disk: about 8.7 GB for the zip plus 13 GB for the frame cache. The zip is read member by member and never unzipped.

## Repository layout

```
src/main.py           CLI: ingest | validate-flow | features | tune | detect | arms | train | evaluate | publish | demo | serve
src/kdrive/           the Kuration plugin (adapter, transforms, filter, methods, operators, analyzer, recipes, causes)
src/kplatform/        the platform: api, agent, worker, job queue, storage, tasks
src/web/              platform UI and CLI-run explorer (vanilla JS + Chart.js)
src/tests/            unit, pipeline and platform tests (no dataset needed)
src/configs/arms/     committed pipeline descriptions for every experiment arm
docs/                 write-up, SDK gaps, platform plan, screenshots
results/<run>/        CSV / PNG / JSON results
```
