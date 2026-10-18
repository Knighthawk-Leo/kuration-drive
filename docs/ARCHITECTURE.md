# Architecture

![How kuration-drive works](architecture.svg)

The picture is the plain-language version. The rest of this page is the technical detail behind it.

## Stages

| # | Stage | Code | Runs on | Output |
|---|---|---|---|---|
| 1 | **Read** comma2k19 from a demo parquet, an unzipped folder, or members of `Chunk_1.zip` (a local file or HTTP range reads) | `kdrive/comma.py`, `kdrive/remote_zip.py` | anywhere | aligned `Segment`: every signal interpolated onto `global_pose/frame_times` (20 Hz) |
| 2 | **Ingest**: decode HEVC to a 160×120 RGB `.npy` cache; route-level split; fit event thresholds on the training pool and freeze them; write one corrupted copy per pool segment and fault type; poison 10% of the pool | `kdrive/ingest.py`, `faults.py`, `events.py` | CPU (server for the full chunk) | `artifacts/<run>/{segments,frames,faulty,previews}/`, `splits.json`, `poisoned.json` |
| 3 | **Validate the state signal**: optical-flow yaw vs IMU gyro yaw; pick the image band and calibrate sign and scale | `kdrive/flowcheck.py` | CPU | `flow_calib.json`, `results/<run>/operator_validation.{csv,png}` |
| 4 | **Score windows** with a Kuration pipeline: `input(adapter="drive/comma2k19") → join_video(NpyFrameProvider) → window(40, 20) → transform("drive/ego-motion") → measure(...)` | `kdrive/pipelines.py::features` | CPU | `windows_<state>.parquet` (one row per 2 s window) |
| 5 | **Tune** τ on clean training-pool segments only (target 5% false alarms); **detect**: recall per fault type, false alarms on held-out clean segments | `pipelines.py::tune/detect`, `kdrive/verdicts.py` | CPU | `thresholds_<state>.json`, `results/<run>/fault_detection_<state>.csv` |
| 6 | **Arms**: four Kuration pipelines over the same poisoned pool, all selecting the same N windows | `pipelines.py::arms` | CPU | `artifacts/<run>/arms/*.parquet`, `src/configs/arms/*.json`, composition CSV |
| 7 | **Train** a steering CNN per arm × seed, then evaluate on clean held-out routes | `kdrive/train.py`, `src/scripts/launch_training.sh` | **A6000** | `results/<run>/runs/*.json` |
| 8 | **Evaluate**: CSVs, charts, `summary_<state>.json` | `kdrive/evaluate.py` | CPU | `results/<run>/` |
| 9 | **Explore** in the web UI | `kdrive/webapp.py`, `src/web/` | CPU | http://localhost:8000 |

## SDK components registered by the plugin (`drive = "kdrive:register"`)

| Kind | Name | What it does |
|---|---|---|
| adapter | `drive/comma2k19` | one segment (`.npz` or raw folder) → ticks with `action=(steer_deg, speed_mps)`, `yaw_rate`, `yaw_abs`, event flags. File-backed, so `workers>1` works |
| transform | `drive/ego-motion` | inputs `media:frame`, `field:action` (with ±1.5 s action context). Farneback flow in a far-field band → yaw proxy; compared with bicycle-model yaw from steering and speed |
| transform | `drive/ego-motion-imu` | same scores with `field:yaw_rate` (IMU) as the state; the laptop path, because the demo parquet has no video |
| filter | `drive/segment-verdict` | drops every window of an INCONSISTENT segment (median r < τ_corr, or \|median lag − baseline\| > τ_lag); keeps INCONCLUSIVE segments |
| method | `drive/uniform` | seeded uniform-random priority (the random baseline the SDK lacks) |
| method | `drive/stratified` | round-robin over fixed-edge strata of a metric, plus rare-event strata |
| operator | `drive/consistency-filter` | the filter above, with its feature space wired in |
| operator | `drive/maneuver-balance` | `sample("drive/stratified")` over yaw-rate ranges 0.5 / 1 / 2 / 4 °/s, plus braking and lane-change strata |
| analyzer | `drive/segment-verdict` | accumulate window scores, then summarize per-segment verdicts |

## The four arms

All four arms read the same pool, in which 10% of segments carry a fault. They select the same N (35% of pool windows) with the same seed.

```python
base = (input(adapter="drive/comma2k19", sources=pool, schema=schema())
        .join_video(frames, provider=NpyFrameProvider(), on="frame_index")
        .window(40, stride=20)
        .transform("drive/ego-motion", flow_sign=+1, band=[...], min_state_std=...)
        .measure("curve_rate", "rate", of="curve") ...)

random       = base.sample("drive/uniform", n=N)
filter_only  = base.consistency_filter(**tau).sample("drive/uniform", n=N)
balance_only = base.maneuver_balance(count=N)
curated      = base.consistency_filter(**tau).maneuver_balance(count=N)
```

## Docker

There is one image, `docker/Dockerfile`. It contains only the dependencies. The SDK and the plugin are installed editable in compat mode, which writes a `.pth` that points at `/workspace/...`. The repo is bind-mounted at `/workspace`, so code changes are live and rebuilding is only needed when dependencies change. `docker-compose.gpu.yml` adds the NVIDIA devices and a CUDA build of torch for the A6000.
