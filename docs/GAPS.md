# Kuration SDK: gaps found while building kuration-drive

Each gap was hit while building this plugin against `kuration-sdk 0.1.0rc5.dev0`. Every entry gives the evidence, what this repo does about it, and a suggested fix. They are ordered by how much they matter for curating real-world (non-game) data.

## A. Blocking for real-world physical-AI data

**1. Action-state checks only understand game key presses.**
`pixel_shift` and `action_state_consistency` decode the DIAMOND/TeaPearce 51-dim vector (11 keys, 2 clicks, one-hot mouse bins) and look for *isolated presses* of fixed lengths. Steering, throttle and joint velocities are continuous and always on, so the "isolated press" concept never applies.
*Here:* `drive/ego-motion` keeps the same idea for continuous controls. It compares the motion implied by the action with the motion observed in the state, reports r, lag and gain per window, and gives segment verdicts in the SDK's CONSISTENT / INCONSISTENT / INCONCLUSIVE form.
*Fix:* a generic `action_spec` (continuous or discrete channels plus an expected-motion function). Alternatively, document the ego-motion pattern as the reference for non-game domains.

**2. `.bin()` only cuts quantile bins, so `BalancedSelector` cannot rebalance a skewed signal.**
Equal counts per *quantile* bin reproduce the natural distribution. On the demo pool, `BalancedSelector` over yaw magnitude left curve windows at 8.8%, against 9.7% for random. A fixed-edge stratified method (`drive/stratified`) doubled them to about 18%, and lifted lane changes from 6% to 14–18% once rare-event strata were added.
*Fix:* `bin(metric, edges=[...])` or `bin(metric, bins=n, mode="width")`, and let `BalancedSelector` take edges.

**3. The transform stage runs serially; `.options(workers=N)` only parallelizes scoring.**
`apply_transforms` walks sources one by one. Optical flow on 3,344 windows took 6 min 18 s with `workers=6`, the same as with one worker (0.11 s × 3,344 ≈ 368 s). Threading inside our transform brought it to 1 min 15 s with identical outputs.
*Fix:* fan sources out over the worker pool in the local executor, as scoring already does.

## B. Friction (worked around, worth fixing)

| # | Gap | Evidence | Workaround here | Suggested fix |
|---|---|---|---|---|
| 4 | No uniform-random sampling method | `sample("equal", n=N)` without `.bin()` raises `method 'uniform-bins' requires binning.axes`; `kur-list methods` has no random method | registered `drive/uniform` (seeded hash priority) | built-in `sample("random", n=)` (every A/B needs a random baseline) |
| 5 | In-memory input cannot use `workers > 1` | documented in `pipeline.md`; `input({sid: rows})` is the easiest path but single-process | file-backed `drive/comma2k19` adapter over per-segment `.npz` | ship a generic `NpzDirAdapter`, or spill in-memory rows to temp files automatically |
| 6 | `input(rows, fields=...)` needs an explicit schema | `ValueError: field map references undeclared schema field 'action'` | explicit `SchemaSpec` | infer a vector field from `fields={"action": [cols]}` |
| 7 | Registered **method** signature is undocumented and differs from filters | docs: "returns one finite priority per segment"; actual call is `fn(segments, strategy, seed=, workers=)` with parameters in `strategy.method_params`. Filters get `(segments, feature_names, seed=, workers=, **params)` | read `strategy.method_params` | document both signatures; pass parameters as kwargs to methods, as for filters |
| 8 | A registered filter with no bins needs `feature_space` | `resolve_feature_space` raises `needs 'feature_space' or binning.axes` even when the filter reads features itself | `drive/consistency-filter` operator wires `feature_space` in | only resolve a feature space when the filter declares that it needs one |
| 9 | Media schema errors are opaque, and `join_video` conflicts with a declared media column | `"timing": "frame-index"` gives `invalid color_space/timing` with no valid values listed (it is `frame_index`). Declaring `media.frame` in the schema *and* calling `join_video` gives `media column 'frame' already exists`, although the schema docs show media declared in the schema | schema without media; `join_video` adds it | list valid values in the error; make `join_video` accept a compatible pre-declared column |
| 10 | Transform failures are skipped per source by default | a bug in a transform printed `[skip] transform source ...` for every source, then `segment pool is EMPTY` | develop with `on_error="raise"` | default to `raise` in strict mode, or show the first traceback |
| 11 | `AnomalyChecker` (the generic verdict core) is not a documented extension point | it works on plain tuples, but is reachable only through gameplay internals | own verdict rule, same three-way semantics | export it under `kuration.analysis` |
| 12 | No decode-once frame cache shared by transforms and training | listed as "Deferred" in `ROADMAP.md` | `NpyFrameProvider` memmaps one decoded `.npy` per segment; transforms, training and the UI all read it | a cache-backed `MediaProvider` in core |

## C. Already known (from the paper and roadmap), confirmed

- `collision` depends on CS2 map meshes, so real data needs a kinematic proxy. We use IMU-derived hard-brake flags instead.
- SLAM has no real-world ground-truth evaluation; comma2k19 `global_pose/frame_positions` provides one. This is wired into the reader, but the SLAM run itself is not done yet.
- `weighted` sampling has no bounded path. This is fine at our scale (around 10k windows); `drive/stratified` is a whole-pool priority method too.
- 11 SDK tests fail instead of skipping when the `h5py` or `fsspec` extras are missing.

## D. What worked well

- **Plugin path.** One `kuration.plugins` entry point registers an adapter, 2 transforms, a filter, 2 methods, 2 operators and an analyzer. `kur-plugin-check drive` reports `PASS drive (9 component(s))`, and `kur-list` shows them with no import of OpenCV or Torch.
- **Look-behind and look-ahead context.** Per-input `lookbehind`/`lookahead` gave the lag search ±1.5 s of action context outside each window without changing windowing.
- **Custom `MediaProvider`.** `probe` / `iter_refs` / `decode_batch` was enough to swap PyAV for a memmapped frame cache.
- **Determinism and provenance.** `pipeline.describe()` is committed for every arm in `src/configs/arms/`.
