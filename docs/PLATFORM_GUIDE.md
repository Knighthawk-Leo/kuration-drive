# Using the platform, step by step

Start it with `docker compose up -d` and open http://localhost:8000 (setup: [RUNNING.md](RUNNING.md)).

## 1. Sign up

![Log in](screenshots/01-login.png)

Sign up with an email and a password. Every source, recipe, dataset, model and job is private to your account. New accounts start with four recipes: `random`, `filter_only`, `balance_only` and `curated`.

## 2. Add a source and watch it ingest

![Sources](screenshots/02-sources.png)

**Upload a file**: a comma2k19 zip with video, such as the ready-made [`samples/kuration-drive-sample.zip`](../samples/README.md) (15 recordings, 11.5 MB), or a demo parquet. Or add the **comma2k19 demo parquet** already on the server, or a **chunk zip** by path or URL. For a zip, the platform pulls only the segments you ask for out of the 8.7 GB remote archive, using HTTP range reads. Keep **Run the fault bench** ticked: it also scores deliberately broken copies of each recording, so detection can be measured.

**What happens behind the card:** the source becomes a graph of jobs.
1. ingest (one job per parquet file, or per segment for a zip);
2. calibrate (event thresholds, plus optical-flow calibration for video);
3. score (Kuration `drive/ego-motion`, in parallel chunks);
4. health (verdicts and likely causes).

**Demo numbers:** the 64-recording demo is 22 jobs and takes about 2 minutes on a laptop. The 4-recording video sample is 8 jobs.

## 3. Read the data health

![Health](screenshots/03-health.png)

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

![A recording with a 1 s clock shift injected](screenshots/04-health-fault.png)

With a 1.0 s shift, the orange line visibly trails the blue one, and most windows turn red. This is exactly the failure the check is built to catch.

## 4. Design a dataset with a recipe

![Recipes](screenshots/05-recipes.png)

A recipe sets the size, a quality bar (drop inconsistent recordings, optionally single bad windows) and the mix (natural, or stratified by turning, with separate strata for braking and lane changes). The **Preview** compares three things before anything is built: the whole pool, a random selection of the same size, and this recipe.

**Curated recipe on the demo:** 1,049 of 2,999 windows.

| | Whole pool | Random, same size | Curated recipe |
|---|---|---|---|
| From inconsistent recordings | 3.9% | 3.2% | **0%** |
| Curves | 9.6% | 9.3% | **18.1%** |
| Lane changes | 6.2% | 8.1% | **14.9%** |
| Hard braking | 0.7% | 1.3% | **2.1%** |

The preview is an estimate from stored window scores; the built dataset came out at 18.4% curves.

## 5. Build it

![Datasets](screenshots/06-datasets.png)

**Build dataset** runs the recipe as a real Kuration pipeline on a worker. It writes:
- `manifest.parquet`: which recording and which 2 s window;
- Kuration shards;
- `datasheet.json`: the recipe, the thresholds used, the verdicts in the pool, the composition, and the exact SDK pipeline. A dataset can therefore always be rebuilt and audited.

For video sources, **Export training bundle** packs everything a GPU host needs to train on this dataset.

## 6. Train on the A6000, upload, publish

![Models](screenshots/07-models.png)

1. On the GPU host, train the bundle: `make train-bundle BUNDLE=datasetN` in the GPU container.
2. Upload the resulting `.tgz` here. Its held-out error appears: overall, on curves and on straights.
3. Save a Hugging Face write token (stored encrypted) and **Publish**.

The model in the screenshot is a 40-step CPU smoke test that checks the path end to end; its numbers are not a result. The command-line `publish` command refuses to publish unless curated beats random by more than the seed-to-seed noise.

## 7. Watch the cluster

![Cluster](screenshots/08-cluster.png)

Every host runs a **node agent**. Whenever it has a free worker slot and enough memory, it takes the next job (with a per-user limit) and starts a **dedicated container for that one job**. It then collects its log and retries a crashed job up to 3 times. Each row here is one of those containers. Click a row to read its log.

## 8. CLI runs

![CLI runs, overview](screenshots/09-explorer-overview.png)

**CLI runs** (top right) shows results of command-line runs, such as the full Chunk 1 run on the A6000. **Fault detection** there lets you move the thresholds and see recall and false alarms change live:

![CLI runs, fault detection](screenshots/10-explorer-faults.png)

The histogram on the right explains the result. Clean recordings (green) cluster near r = 0.9. Reversed sensors (red) sit near −1. Clock shifts (blue) and stuck sensors (amber) spread out in between. The threshold τ, tuned on clean data only, sits in the gap between them.
