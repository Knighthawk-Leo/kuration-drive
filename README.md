# kuration-drive: taking Kuration from games to real driving

A [Kuration SDK](https://arxiv.org/abs/2610.09305) plugin, and a small multi-user platform around it, that curates **real driving logs** for action-conditioned training. The data is comma2k19: dashcam video, CAN steering and speed, and a 9-axis IMU.

World models and driving policies learn *action → consequence*, and real logs break that pairing:
- sensor clocks drift, steering sensors get wired backwards or freeze, so the log says "left" while the car goes straight;
- highway driving is mostly straight, so curves, lane changes and braking are rare.

kuration-drive does three things:

1. **Checks every recording.** For each 2 s window it compares the yaw rate *implied by the actions* (steering and speed through a bicycle model) with the yaw rate *observed* by the camera (optical flow) or the IMU. A disagreeing recording gets a verdict and a likely cause.
2. **Builds better datasets.** Inconsistent recordings are dropped, and the rest is stratified so rare manoeuvres get a fair share.
3. **Proves it.** The same steering model is trained on equal-size random and curated selections (3 seeds each, A6000). Curated data cuts steering error on curves by **19%** (6.62° → 5.38°), with no change overall; the cost is on straight road (see below).

More detail: the write-up in [docs/README.md](docs/README.md), SDK gaps with fixes in [docs/GAPS.md](docs/GAPS.md), and the platform design in [docs/PLATFORM_PLAN.md](docs/PLATFORM_PLAN.md).

---

## Results at a glance

| | Demo (laptop) | Chunk 1 (A6000 server) |
|---|---|---|
| Data | 64 recordings, 21 routes, logs only | 188 recordings with video, 21 routes |
| What "observed motion" is | IMU gyro | camera optical flow |
| Does the observed signal measure real motion? | n/a (it *is* the IMU) | flow vs gyro **r = 0.89** (0.96 on a 12-segment sample) |
| Faults caught: clock shift 0.25 / 0.5 / 1.0 s | 92% / 92% / 94% | **95% / 96% / 97%** |
| Faults caught: reversed steering | 94% | **97%** |
| Faults caught: stuck steering | 78% | **86%** |
| False alarms on held-out clean recordings | **0 / 13** | **1 / 39 (3%)** |
| Right cause named (of judgeable faulty recordings) | **228 / 233 (98%)** | (not run on the server yet) |
| Faulty windows: random → curated (10% of recordings poisoned) | 7.9% → 3.8% | **10.6% → 0.9%** |
| Curve windows: random → curated | 9.6% → 18.2% | **10.0% → 18.4%** |
| Lane-change windows: random → curated | 7.3% → 14.3% | **5.7% → 14.3%** |
| Steering error on curves, random → curated | n/a (no video) | **6.62° → 5.38° (−19%)**, 3 seeds each |
| Steering error overall, random → curated | n/a (no video) | 1.75° → 1.73° (no significant change) |

How to read it:
- **Recall** is measured on deliberately corrupted copies of the training recordings, so the true answer is known.
- **False alarms** are measured on routes the thresholds never saw.
- **Almost every miss is a recording judged *inconclusive*.** These are nearly straight drives, where a desynced steering log carries too little signal to detect and also does little harm to training.

### Does curated data train a better model?

The same ResNet-18 steering model (3 stacked frames plus speed) was trained on each arm: same size (3,052 windows), same 3,000 steps, 3 seeds each. It was scored on held-out routes the arms never saw. The numbers are steering-wheel error in degrees, mean ± standard deviation over seeds.

| Training data | All windows | Curves | Straights |
|---|---|---|---|
| random | 1.75 ± 0.04 | 6.62 ± 0.14 | **1.02 ± 0.07** |
| filter_only (drop inconsistent) | **1.68 ± 0.05** | 5.90 ± 0.26 | 1.06 ± 0.03 |
| balance_only (stratify turning) | 1.84 ± 0.01 | 6.27 ± 0.33 | 1.27 ± 0.08 |
| **curated** (filter, then stratify) | 1.73 ± 0.05 | **5.38 ± 0.11** | 1.31 ± 0.05 |

What it shows:
- **Filtering alone helps everywhere it matters.** Removing the corrupted recordings lowers error overall (−4%) and on curves (−11%), and leaves straights unchanged within noise.
- **Balancing alone is worse than nothing overall.** It oversamples turning windows *including the corrupted ones*, which is exactly where a reversed or delayed steering label does the most damage. Curves improve only 5%.
- **Filter first, then balance, is more than the sum of its parts.** Curves improve 19% (−1.24°, ten times the seed-to-seed spread), the largest effect in the study, with no significant change overall.
- **The cost is honest and expected.** Stratifying cuts the share of straight-road windows roughly in half (on the demo pool, from 55% to 25% of training windows), so error on straight road rises by 0.29° (1.02° → 1.31°). A recipe can trade this off with a smaller curve share; that's one setting in the stratification edges.

This passes the publish gate (curated beats random on curves by more than the random runs' spread), so the curated model qualifies for the Hugging Face sample.

---

## Using the platform, step by step

Start it with `docker compose up -d` and open http://localhost:8000 (setup is under [Running it](#running-it)).

### 1. Sign up

![Log in](docs/screenshots/01-login.png)

Sign up with an email and a password. Every source, recipe, dataset, model and job is private to your account. New accounts start with four recipes: `random`, `filter_only`, `balance_only` and `curated`.

### 2. Add a source and watch it ingest

![Sources](docs/screenshots/02-sources.png)

Add the **comma2k19 demo parquet**, or a **chunk zip**. For a zip, the platform pulls only the segments you ask for out of the 8.7 GB remote archive, using HTTP range reads. Keep **Run the fault bench** ticked: it also scores deliberately broken copies of each recording, so detection can be measured.

**What happens behind the card:** the source becomes a graph of jobs.
1. ingest (one job per parquet file, or per segment for a zip);
2. calibrate (event thresholds, plus optical-flow calibration for video);
3. score (Kuration `drive/ego-motion`, in parallel chunks);
4. health (verdicts and likely causes).

**Demo numbers:** the 64-recording demo is 22 jobs and takes about 2 minutes on a laptop. The 4-recording video sample is 8 jobs.

### 3. Read the data health

![Health](docs/screenshots/03-health.png)

- **Tiles:** Consistent (actions match the observed motion), Inconsistent, or Inconclusive (too little turning to judge). Demo: **58 / 2 / 4**.
- **Likely causes:** why recordings failed: *clock desync* (with its size), *reversed sensor*, *stuck sensor* or *weak coupling*.
- **Action lag over time:** each recording's median lag between steering and motion, per vehicle. Clean data sits at about −0.1 s, because the car's yaw trails the steering wheel. A vehicle drifting away from that line has a clock problem.
- **Fault bench:**
  - Left table: how many corrupted copies were flagged, per fault type.
  - Right table: which cause each was given. Demo: clock shifts are named *clock desync* 141 of 142 times, reversed sensors 48/48, stuck sensors 39/41.
- **Recordings and detail:**
  - Orange line: the yaw the logged steering implies. Blue line: what the IMU measured. Video sources add the camera's optical-flow yaw.
  - The strip under the chart marks each 2 s window green (agrees), red (disagrees) or grey (not enough turning).

**View as** replays the same recording with an injected fault:

![A recording with a 1 s clock shift injected](docs/screenshots/04-health-fault.png)

With a 1.0 s shift, the orange line visibly trails the blue one, and most windows turn red. This is exactly the failure the check is built to catch.

### 4. Design a dataset with a recipe

![Recipes](docs/screenshots/05-recipes.png)

A recipe sets the size, a quality bar (drop inconsistent recordings, optionally single bad windows) and the mix (natural, or stratified by turning, with separate strata for braking and lane changes). The **Preview** compares three things before anything is built: the whole pool, a random selection of the same size, and this recipe.

**Curated recipe on the demo:** 1,049 of 2,999 windows.

| | Whole pool | Random, same size | Curated recipe |
|---|---|---|---|
| From inconsistent recordings | 3.9% | 3.2% | **0%** |
| Curves | 9.6% | 9.3% | **18.1%** |
| Lane changes | 6.2% | 8.1% | **14.9%** |
| Hard braking | 0.7% | 1.3% | **2.1%** |

The preview is an estimate from stored window scores; the built dataset came out at 18.4% curves.

### 5. Build it

![Datasets](docs/screenshots/06-datasets.png)

**Build dataset** runs the recipe as a real Kuration pipeline on a worker. It writes:
- `manifest.parquet`: which recording and which 2 s window;
- Kuration shards;
- `datasheet.json`: the recipe, the thresholds used, the verdicts in the pool, the composition, and the exact SDK pipeline. A dataset can therefore always be rebuilt and audited.

For video sources, **Export training bundle** packs everything a GPU host needs to train on this dataset.

### 6. Train on the A6000, upload, publish

![Models](docs/screenshots/07-models.png)

1. On the GPU host, train the bundle: `make train-bundle BUNDLE=datasetN` in the GPU container.
2. Upload the resulting `.tgz` here. Its held-out error appears: overall, on curves and on straights.
3. Save a Hugging Face write token (stored encrypted) and **Publish**.

The model in the screenshot is a 40-step CPU smoke test that checks the path end to end; its numbers are not a result. The command-line `publish` command refuses to publish unless curated beats random by more than the seed-to-seed noise.

### 7. Watch the cluster

![Cluster](docs/screenshots/08-cluster.png)

Every host runs a **node agent**. Whenever it has a free worker slot and enough memory, it takes the next job (with a per-user limit) and starts a **dedicated container for that one job**. It then collects its log and retries a crashed job up to 3 times. Each row here is one of those containers. Click a row to read its log.

### 8. CLI runs

![CLI runs, overview](docs/screenshots/09-explorer-overview.png)

**CLI runs** (top right) shows results of command-line runs, such as the full Chunk 1 run on the A6000. **Fault detection** there lets you move the thresholds and see recall and false alarms change live:

![CLI runs, fault detection](docs/screenshots/10-explorer-faults.png)

The histogram on the right explains the result. Clean recordings (green) cluster near r = 0.9. Reversed sensors (red) sit near −1. Clock shifts (blue) and stuck sensors (amber) spread out in between. The threshold τ, tuned on clean data only, sits in the gap between them.

---

## How we used the Kuration SDK

Everything is an **external plugin**. There is no fork or patch of the SDK, and it's loaded through one entry point:

```toml
[project.entry-points."kuration.plugins"]
drive = "kdrive:register"
```

`kur-plugin-check drive` reports `PASS drive (9 component(s))`.

| SDK extension point | What we registered | What it does here |
|---|---|---|
| `register_adapter` | `drive/comma2k19` | Turns one recording (prepared `.npz` or raw folder) into ticks: `action = (steer, speed)`, IMU yaw rate, event flags. File-backed, so `.options(workers=N)` works. |
| `MediaProvider` + `.join_video()` | `NpyFrameProvider` | Serves the decoded 160×120 frame cache by frame index, so HEVC is decoded once and shared by scoring, training and the UI. |
| `register_batch_transform` | `drive/ego-motion`, `drive/ego-motion-imu` | Per window: zero-lag r, best lag over ±1.5 s, gain, and *measured or not*. Uses per-input `lookbehind`/`lookahead` so the lag search sees action context outside the window. |
| `register_filter` | `drive/segment-verdict` | Pre-pass filter: drops every window of a recording judged inconsistent (median r and lag across its windows). |
| `register_method` | `drive/uniform`, `drive/stratified` | Uniform-random baseline (the SDK has none), and equal windows per yaw-rate range plus rare-event strata. Built-in quantile bins can't oversample a skewed tail; see [GAPS #2](docs/GAPS.md). |
| `register_operator` | `drive/consistency-filter`, `drive/maneuver-balance` | Become ordinary `Pipeline` methods (`.consistency_filter(...)`, `.maneuver_balance(...)`). |
| `register_analyzer` | `drive/segment-verdict` | Accumulates window scores into per-recording verdicts for reports. |
| `SchemaSpec`, `OutputSpec`, `.output()` | | Typed fields, and the dataset shards written by the dataset builder. |
| `.describe()`, `.options(seed=…)`, `validate_parameters` | | Reproducible, committed pipeline configs; deterministic selection; recipe validation with the SDK's own JSON-Schema subset. |

The curated dataset is one ordinary Kuration pipeline:

```python
base = (input(adapter="drive/comma2k19", sources=recordings, schema=schema())
        .join_video(frames, provider=NpyFrameProvider(), on="frame_index")   # video sources only
        .window(40, stride=20)                                               # 2 s windows, 1 s stride
        .transform("drive/ego-motion", flow_sign=+1, band=[...], min_state_std=...)
        .measure("curve_rate", "rate", of="curve")
        .measure("yaw_abs_mean", "mean", of="yaw_abs"))

curated = (base.consistency_filter(tau_corr=τc, tau_lag=τl, lag_center=-0.1, min_measured=3)
               .maneuver_balance(count=N)          # stratified by yaw rate, plus braking and lane-change strata
               .options(seed=7))
curated.output("datasets/curated", spec=output_spec)   # Kuration shards
```

The other three experiment arms differ only in the last two lines. Building this exposed **three significant SDK gaps and nine smaller ones**, all written up with evidence and suggested fixes in [docs/GAPS.md](docs/GAPS.md). The three most important:
- action-state checks only understand game key presses;
- `bin()` can't rebalance a skewed signal;
- transforms run serially even with `workers=N` (threading inside our transform made it 5× faster).

---

## Running it

### The platform (laptop, CPU)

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

### The CLI pipeline

```bash
docker compose run --rm dev make demo       # 64 real recordings, logs only, ~2 min
docker compose run --rm dev make sample     # 12 video recordings from the remote zip (~450 MB)
docker compose run --rm dev make test       # unit, pipeline and platform tests
```

Without Docker (what `run.yaml` does): `pip install -r requirements.txt && python src/main.py demo`.

### The A6000 server (GPU work, separate compose file)

```bash
export UID; export GID=$(id -g)
G="-f docker-compose.gpu.yml"
docker compose $G build
docker compose $G run --rm dev make server-download              # Chunk_1.zip, 8.7 GB
docker compose $G run --rm dev make server-all GPUS=4 PER_GPU=2  # decode, score, arms, 12 training runs
docker compose $G run --rm dev make server-pack                  # results bundle for the laptop UI
```

The GPU needs the NVIDIA Container Toolkit on the host; the launcher refuses to start if torch can't see a GPU. Disk: about 8.7 GB for the zip plus 13 GB for the frame cache. The zip is read member by member and never unzipped.

## Layout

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
