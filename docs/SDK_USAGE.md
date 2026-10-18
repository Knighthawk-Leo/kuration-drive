# How kuration-drive uses the Kuration SDK (technical)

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
| `register_method` | `drive/uniform`, `drive/stratified` | Uniform-random baseline (the SDK has none), and equal windows per yaw-rate range plus rare-event strata. Built-in quantile bins can't oversample a skewed tail; see [GAPS #2](GAPS.md). |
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

The other three experiment arms differ only in the last two lines. Building this exposed **three significant SDK gaps and nine smaller ones**, all written up with evidence and suggested fixes in [docs/GAPS.md](GAPS.md). The three most important:
- action-state checks only understand game key presses;
- `bin()` can't rebalance a skewed signal;
- transforms run serially even with `workers=N` (threading inside our transform made it 5× faster).
