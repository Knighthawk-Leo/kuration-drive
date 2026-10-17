# kuration-drive: action-state curation for real driving data

## Problem

World models and driving policies learn *action → consequence*. Real driving logs break that pairing in two ways:

1. **Broken action-state pairs.** Clock drift between sensors, miscalibrated or inverted steering sensors, and frozen CAN values mean the log can say "steer left" while the camera goes straight. A model trained on such pairs learns the wrong cause and effect. This is the real-world version of the Kuration paper's finding that only *action-state consistency* curation improved playability.
2. **Skewed coverage.** Highway logs are mostly straight cruising. Curves, lane changes and braking are rare, which is exactly where models fail.

Kuration already solves (1) for games, but its `pixel_shift` and `action_state_consistency` operators only understand isolated key presses in the DIAMOND 51-dim action format. Steering is continuous and always on. The paper's open question, whether these curation axes transfer to real data, is the problem taken on here.

## Approach: an external Kuration plugin, `drive/*`

The plugin uses only the SDK's extension points (one `kuration.plugins` entry point; `kur-plugin-check drive` passes with 9 components). It runs on **comma2k19**: real CAN steering and speed, a 9-axis IMU, a forward camera, and ground-truth poses. See [ARCHITECTURE.md](ARCHITECTURE.md).

- **`drive/ego-motion` transform: continuous-control action-state consistency.** For every 2 s window it compares the yaw rate *implied by the action* (kinematic bicycle model on steering and speed) with the yaw rate *observed in the state*. The state is horizontal optical flow in a far-field image band (Farneback, as in `pixel_shift`), or the IMU gyro (`drive/ego-motion-imu`). It outputs zero-lag r, the lag of the best r (searched ±1.5 s using the SDK's per-input look-behind/look-ahead), gain, and a *measured* flag. Straight windows are inconclusive rather than judged.
- **`drive/segment-verdict` filter.** Each one-minute segment gets CONSISTENT / INCONSISTENT / INCONCLUSIVE from its median r and median lag, mirroring the SDK's three-way verdicts. Thresholds are tuned **only on clean training-pool segments**, targeting 5% false alarms. False alarms are then measured on held-out routes.
- **`drive/maneuver-balance`.** Stratifies on observed yaw-rate ranges (0.5/1/2/4 °/s), plus strata for braking and lane changes. `BalancedSelector` cannot do this (see GAPS #2).
- **Ground truth for evaluation.** Faults with exact labels are injected into copies of the pool segments: time shifts of 0.25, 0.5 and 1 s, sign flip, and stuck sensor. They touch only the CAN action stream, never the camera or IMU. Labels are never curation inputs. Splits are route-level.
- **Proof that curation helps.** Four arms of equal size are built from the same poisoned pool (10% of segments faulty), each by a Kuration pipeline: `random`, `filter_only`, `balance_only` and `curated`. A ResNet-18 steering model (3 stacked frames + speed) is trained per arm for the same number of steps, with 3 seeds, and scored on clean held-out routes, overall and on curves.

## Results so far

**Full-scale run (A6000 server): comma2k19 Chunk 1, 188 video segments, 21 routes, 54,613 scored windows, optical-flow state.**

| | shift 0.25 s | shift 0.5 s | shift 1.0 s | sign flip | stuck | false alarms, held-out clean |
|---|---|---|---|---|---|---|
| flagged (of 149) | 95% | 96% | 97% | 97% | 86% | **1 / 39 (3%)** |

- Flow yaw against the gyro: pooled r = 0.89 over all 188 segments (horizon band).
- Arms (3,052 windows each): faulty windows fall from 10.6% (random) to 0.3% (filter_only) and 0.9% (curated). Curves rise from 10.0% to 18.4%, lane changes from 5.7% to 14.3%, and braking from 1.2% to 2.3%.
- Steering A/B (ResNet-18, 3 seeds per arm, held-out routes): curve error falls from 6.62 ± 0.14° (random) to **5.38 ± 0.11° (curated, −19%)**. Overall error is unchanged (1.75° vs 1.73°). Error on straights rises from 1.02° to 1.31°, because curated training data has fewer straight windows.

**Does the observed-state signal measure real motion?** Yes. On 12 real video segments, optical-flow yaw against the independent IMU gyro gives pooled **r = 0.96** (1 s means); the best band is the horizon strip and the sign is +1. Per segment, r ranges from 0.69 (night, low texture) to 0.999.

**Does it catch bad data?** Demo parquet: 64 segments, 21 routes, IMU state, 18,757 windows.

| | shift 0.25 s | shift 0.5 s | shift 1.0 s | sign flip | stuck | false alarms, held-out clean |
|---|---|---|---|---|---|---|
| flagged | 92% | 92% | 94% | 94% | 78% | **0 / 13** |
| flagged, of conclusive segments | 100% | 100% | 100% | 100% | 98% | |

All misses but one (a stuck sensor) are INCONCLUSIVE segments, meaning nearly straight driving. A desync carries almost no steering signal there, so it does little harm to training. On the 12-segment video sample, optical flow flags 45/45 faulty copies with 0/3 false alarms. That sample is too small to be more than a sanity check.

**Does curation change the training mix?** Each arm has 1,049 windows drawn from the same pool:

| arm | faulty windows | curves | lane changes | hard braking |
|---|---|---|---|---|
| *whole pool* | *9.8%* | *9.6%* | *6.2%* | *0.7%* |
| random | 7.9% | 9.6% | 7.3% | 1.0% |
| filter_only | 3.0% | 9.9% | 6.2% | 1.0% |
| balance_only | 11.1% | 17.9% | 17.6% | 2.1% |
| **curated** | **3.8%** | **18.2%** | **14.3%** | **2.1%** |

The faulty windows left after filtering come from the INCONCLUSIVE segments described above.

**Does curation train a better model?** Yes, where it was meant to. Each arm has the same size, the same steps and 3 seeds, and is scored on held-out Chunk 1 routes. Values are steering error in degrees:

| arm | all windows | curves | straights |
|---|---|---|---|
| random | 1.75 ± 0.04 | 6.62 ± 0.14 | 1.02 ± 0.07 |
| filter_only | 1.68 ± 0.05 | 5.90 ± 0.26 | 1.06 ± 0.03 |
| balance_only | 1.84 ± 0.01 | 6.27 ± 0.33 | 1.27 ± 0.08 |
| **curated** | 1.73 ± 0.05 | **5.38 ± 0.11** | 1.31 ± 0.05 |

- **Filtering:** helps overall and on curves.
- **Balancing a poisoned pool:** amplifies the corrupted turning windows and helps little.
- **Filtering then balancing:** cuts curve error by 19%, ten times the seed spread, with no significant change overall. The trade-off is +0.29° on straights, from the smaller straight-road share.

## SDK gaps (details and fixes in [GAPS.md](GAPS.md))

1. Action-state operators are tied to discrete game key presses.
2. `.bin()` only cuts quantile bins, so `BalancedSelector` reproduces the natural distribution: 8.8% curves against 9.7% for random, and 18% with `drive/stratified`.
3. Transforms run serially even with `workers=N`. Threading inside our transform made it 5× faster.

Smaller gaps: there is no random sampler; the registered-method signature is undocumented; and media-schema errors are opaque.

## Limits

- Chunk 1 is commute driving on one highway in one car (a RAV4). "Rare manoeuvres" here means curves, lane changes and braking, not intersections.
- The faults are synthetic. Real desync may be gradual or partial.
- The steering CNN is a proxy for training-data quality. The next step is an action-conditioned world model (DIAMOND-style) trained on the same arms.
- The comma2k19 poses are wired into the reader but the SLAM ground-truth check (GAPS C) has not been run yet.
