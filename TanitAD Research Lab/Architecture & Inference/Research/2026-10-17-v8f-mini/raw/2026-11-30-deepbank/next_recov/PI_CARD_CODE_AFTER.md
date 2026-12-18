# PI card: after the code test (BLOCKED) and the state probe (H-PART), train the along head only where O reads T's own code? (MM, 2026-12-18)

## What the reads say (MEASURED)
Sources: `next_recov/codecarry/RESULT_CODECARRY_{BS4,BS}.json` (PREREG_CODECARRY, sha 77794e05), `RESULT_HPROBE_{BS4,BS}.json` (PREREG_HPROBE,
sha 5bd77dc5), `C3_DIAG.md`. Tier: T1-kin aged P30 replay, first scored call, 1,271 windows of 141 eval episodes. Every condition except OWN
hands the model a label, so those are T0 diagnostics and never driving performance. Intervals: episode-cluster bootstrap, B 2000, rng 0. They
answer the episode question only (one training run per seed).

**Code test: BLOCKED on both pairs.** Control C3 failed (0.602 m/s against the bar 0.10). The control assumed the label speed `v_a_ms` is the
logged speed at NOW. The label schema defines it as the logged speed **2 s after NOW** (`V9_SCHEMA.md:52`). At that time it matches to a median
0.007 m/s (measured). The mistake is in my pre-registration. The name stays BLOCKED.

Beside the name, the contrast it was built to read (names nothing):

| arm pair | G = g(true code) - g(own code), seed 0 / seed 1 | Pearson(true) - Pearson(another clip's code) | share of G from the 8 speed cells |
|---|---|---|---|
| BS4 (W 4.0) | 0.354 [0.324, 0.388] / 0.276 [0.230, 0.330] | 0.72 / 0.71 | 0.55 / 0.49 |
| BS (W 1.0) | 0.345 [0.292, 0.402] / 0.220 [0.164, 0.282] | 0.70 / 0.66 | 0.59 / 0.57 |

Reading (HYPOTHESIS): on teacher-forced training rows (p_gt 0.2), O receives the logged speed 2 s ahead. The head learned to read the gap from
that future label. When driving, T's own code does not carry it. With its own code the head reads g 0.03 to 0.06.

**State probe: H-PART on both pairs**, all controls pass. A linear or kernel probe of O's read h under T's OWN code, held out by episode:

| arm | skill(h, own code) | E = skill(h) - skill(own speed only) | slope g of the probe | slope g of the trained head |
|---|---|---|---|---|
| BS4 s0 / s1 | 0.129 [0.061, 0.190] / 0.076 [0.005, 0.145] | 0.054 [-0.001, 0.109] / 0.054 [-0.005, 0.108] | 0.22 / 0.17 | 0.055 / 0.041 |
| BS s0 / s1 | 0.101 [0.035, 0.164] / 0.099 [0.031, 0.168] | 0.050 [0.005, 0.096] / 0.070 [0.016, 0.120] | 0.17 / 0.17 | 0.036 / 0.032 |

So h under T's own code holds part of the gap: about 4 times what the trained head reads out of it. A little of that is beyond what the own speed
alone gives. My guess before the data was H-PART with skill 0.05 to 0.20, and both matched.

## What it means (committed in PREREG_HPROBE before data)
"H-PART: both on the card, with the numbers": the supervision mask, and an input that carries the gap.

## Options
| # | arm | what it tests | cost | needs |
|---|---|---|---|---|
| 1 | **Supervision mask (recommended)**: BSM_sK = BS_sK argv (W 1.0) plus one new flag. The head's supervised term counts only rows where O read T's own code (teacher-forced rows left out). Every other lever is unchanged. | Does a head taught only where it drives read the gap that h holds (g about 0.2) and lower the aged along excess past the 1.0 m bar? | 2 arms on the dev box, about 35 min training each; a launch kit with the new flag's gate entry and mutant tests; the CPU read with four families. T9r and BS rollouts are reused as controls. | your go |
| 2 | An input that carries the gap, for example a speed read from vision into O, with or without the mask | The probe finds only part of the gap in h (skill 0.08 to 0.13). An input could carry the rest. | An architecture change: design and pre-registration first, then 2 arms | your go on the design |
| 3 | Not now | | | |

Running now without a go (CPU only, no training): a zero-training proxy for option 1. A linear readout of h under own code, fitted on the
141 frozen TRAINING clips only, replaces the head at inference on eval-141. It is pre-registered before any data. If it lowers the aged along
excess, option 1 has a measured floor before any GPU time. If it does not, option 2 moves up.
