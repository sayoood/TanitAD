# STRATEGIC family (route following) -- refcv9 E2, report-only

STRATEGIC (route following vs the TRUE nav command; refcv9 E2 arms are --no-strategic)

Tier: T1 self-action open loop. Estimator: episode-cluster bootstrap; cross-arm = PAIRED on windows informative for both.
Caveat: one training run per arm: a separated interval answers 'another draw of EPISODES' only (H-ESTIM-SEED-1).
Control: PASS: REF - REF reads exactly 0.0 on every readout and seed.

| arm:seed | readout | n inf | compliance TRUE (mean [lo, hi]) | true-shuffled | true-zero | true-flipped |
|---|---|---|---|---|---|---|
| D1:s0 | plan | 270 | +0.6333 [+0.5470, +0.7115] | +0.1963 | +0.2222 | +0.3556 |
| D1:s0 | gstr | 459 | +0.3224 [+0.1735, +0.4652] | +0.0000 | +0.0000 | +0.0000 |
| D1:s0 | anchor | 213 | +0.6761 [+0.6000, +0.7571] | +0.1972 | +0.2207 | +0.3146 |
| D1:s1 | plan | 270 | +0.6259 [+0.5487, +0.6990] | - | - | - |
| D1:s1 | gstr | 459 | +0.3224 [+0.1735, +0.4652] | - | - | - |
| D1:s1 | anchor | 251 | +0.6574 [+0.5854, +0.7334] | - | - | - |
| K2:s0 | plan | 270 | +0.6963 [+0.6178, +0.7660] | +0.2222 | +0.2778 | +0.4296 |
| K2:s0 | gstr | 459 | +0.2941 [+0.1307, +0.4546] | +0.0000 | +0.0000 | +0.0000 |
| K2:s0 | anchor | 232 | +0.6681 [+0.5797, +0.7457] | +0.1422 | +0.2026 | +0.3060 |
| K2:s1 | plan | 270 | +0.6815 [+0.6073, +0.7481] | - | - | - |
| K2:s1 | gstr | 459 | +0.2941 [+0.1307, +0.4546] | - | - | - |
| K2:s1 | anchor | 261 | +0.6897 [+0.6199, +0.7550] | - | - | - |

## ARM - K2, paired on windows informative for both

| pair:readout:seed | delta [lo, hi] | separated | n |
|---|---|---|---|
| D1-K2:plan:s0 | -0.0630 [-0.1115, -0.0166] | True | 270 |
| D1-K2:gstr:s0 | +0.0283 [-0.0539, +0.1049] | False | 459 |
| D1-K2:anchor:s0 | -0.0106 [-0.0487, +0.0272] | False | 189 |
| D1-K2:plan:s1 | -0.0556 [-0.0978, -0.0175] | True | 270 |
| D1-K2:gstr:s1 | +0.0283 [-0.0539, +0.1049] | False | 459 |
| D1-K2:anchor:s1 | -0.0488 [-0.1020, +0.0000] | False | 246 |
