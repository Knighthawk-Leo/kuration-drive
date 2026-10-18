# Results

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

## Does curated data train a better model?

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
