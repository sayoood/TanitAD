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

## The zero-training proxy, first form (H-ST-RH-1, READ 2026-12-18)
A linear readout of h under own code, fitted on the first scored calls of the 141 frozen TRAINING clips (aged rows only), replaced the head at
inference on eval-141 (CPU, no training). Source: `next_recov/ridgehead/RESULT_RH.json`, read under `AMEND_A1_RIDGEHEAD.md` (the identity
control as written failed by 0.0003 m on a smaller last batch; the amended full-grid form passed at exactly 0.0). All controls pass.

| what | RH - BS, seeds pooled, 95 % interval (episode question only) |
|---|---|
| **primary: aged along excess (name R-LOWERS)** | **-1.464 m [-2.391, -0.482]**, seeds -1.671 / -1.257 |
| aged part of that excess (post-hoc split, names nothing) | +0.511 m [-0.558, 1.734]: the aged drive did not improve |
| fresh part (post-hoc split, names nothing) | +1.975 m [1.570, 2.414]: the fresh drive got about 2 m worse |
| readout skill on eval aged first calls | -0.038 / -0.130 (Pearson 0.008 / 0.084): it does not read the gap on eval |
| four families, fresh | LONGITUDINAL MIXED (along MAE +1.77 m WORSE), LATERAL not separated, TACTICAL WORSE (+2.10 m), STRATEGIC MIXED (30 m arc WORSE) |

The committed meaning of R-LOWERS is "option 1 goes to you first", and it stays written. In substance, though, the name came from a
fresh loss, not from reading the gap: the readout learned a constant +0.55 to +0.76 m/s offset from aged-only rows (HYPOTHESIS: that offset
carries the fresh loss). So this proxy gives option 1 **no measured floor**. The same split of BS's own earlier gain (-0.363 m against T9r)
shows it is a real aged gain (aged part -0.351 m, fresh part +0.012 m).

## The proxy's second form (H-ST-RH-2, READ 2026-12-18): W-LOWERS
`next_recov/ridgehead_w/PREREG_RIDGEHEAD_W.md`, frozen 15:52:48Z before any data; result `next_recov/ridgehead_w/RESULT_RW.json`. The readout
is fitted on aged AND fresh first calls of the training clips (where it drives); the primary is the aged part, with the fresh drive required
non-inferior. All controls pass (identity over the full aged grid: 0.0).

| what | RW - BS, seeds pooled, 95 % interval (episode question only) |
|---|---|
| **primary: aged along error (name W-LOWERS)** | **-0.747 m [-1.215, -0.270]**, seeds -0.561 / -0.932 |
| fresh along error (must not be worse) | +0.027 m [-0.167, 0.227]: non-inferior |
| aged, four families | LONGITUDINAL: speed MAE -0.24 m/s and along MAE -0.89 m better; LATERAL: yaw-rate MAE -3.5 deg/s better; TACTICAL: -0.99 m better; STRATEGIC: not computed on the aged grid |
| fresh, four families | all not separated (STRATEGIC 30, 50, 80 m included); no fresh cell worse |
| against T9r, aged part | -1.098 m [-1.646, -0.530]: past 1.0 m on the point, but the interval does not clear the bar |

Committed meaning: **option 1 has a measured floor and comes to you first.** What the floor is made of is still open: the readout is mostly a
positive constant (+0.19 to +0.26 m/s; its fit chose the strongest shrinkage, out-of-fold skill below 0) plus a small part that tracks h
(Pearson 0.19 to 0.28 on eval).

## The constant-offset control (H-ST-RH-3, READ 2026-12-18): H-READS
`next_recov/ridgehead_c/PREREG_RIDGEHEAD_C.md`, frozen 17:14:31Z before any data; result `next_recov/ridgehead_c/RESULT_RC.json`. The same arm
with the readout's weights set to zero, so only its constant (+0.26 / +0.19 m/s) is left. All controls pass.

| what | aged along error, 95 % interval (episode question only) |
|---|---|
| **RW minus the constant (primary, name H-READS)** | **-1.328 m [-1.929, -0.741]**, seeds -1.335 / -1.322 |
| the constant minus BS | +0.582 m [0.130, 1.011]: the constant alone makes the aged drive worse (speed, along, headway, tactical all worse) |
| RW minus BS (from H-ST-RH-2) | -0.747 m, the sum of the two lines above to 0.0 m |

So the gain is not a speed bias: it comes from the part of the readout that follows h, i.e. from reading the gap. **Option 1 stays first
(committed meaning).** It needs your go: 2 arms on the dev box, about 35 min training each, after a launch kit (the new flag's gate entry and
mutant tests). Its read will use the RW form: the aged part primary, the fresh drive required non-inferior, four families.

## PI go (2026-12-19): option 1
"Yes, build and run". Pre-registered as H-ST-BSM-1: `next_recov/l2/PREREG_L2_BSM.md` (sha256 8d24c57c..., frozen 2026-12-19T13:28:05Z), go
record `next_recov/bsm/records/PI_GO_BSM.json`. Build brief `next_recov/bsm/BRIEF_BSM_BUILD.md`.

## The proxy's every-call form (H-ST-RH-4, READ 2026-12-20): UNRESOLVED, twice
`next_recov/ridgehead_e/PREREG_RIDGEHEAD_E.md`; result `next_recov/ridgehead_e/RESULT_RE.json`. The same ridge readout, fitted on every
scored call of the 141 training clips (aged and fresh rows) instead of RW's rows. All six controls pass (the identity check reads max abs diff
0.0 over 141 files). Tier T1-kin/hb0.2; paired episode-cluster bootstrap over the 141 eval episodes, B 2000 (episode question only).

| what | 95 % interval, seeds pooled |
|---|---|
| **RE minus RW, aged part (primary)** | **+0.395 m [-0.095, +0.925]**, seeds +0.298 / +0.492 |
| RE minus BS, fresh drive (must be non-inferior) | +0.418 m [+0.160, +0.689]: worse |
| RE minus T9r, aged part | -0.703 m [-1.503, +0.134] |

A fit-seed check (`next_recov/ridgehead_e/PREREG_RE_FITSEED.md`, frozen 2026-12-20T07:20:00Z) found that seed 0's lambda moves with the
fold draw (1e4 at fold rng 0, 1e5 at rng 1; seed 1 is 1e6 at every rng), so seed 0 was refitted at rng 1 and its two rollouts re-run
(`next_recov/ridgehead_e/out/fs1/RESULT_RE_FS1.json`, all controls pass):

| what | 95 % interval, seeds pooled |
|---|---|
| **RE' minus RW, aged part** | **+0.275 m [-0.213, +0.789]**, seeds +0.058 / +0.492 |
| RE' minus BS, fresh drive | +0.252 m [-0.003, +0.518]: not non-inferior |
| RE' minus RE | aged -0.120 m [-0.362, +0.115], fresh -0.166 m [-0.270, -0.059] |

Four families, RE' minus RW, aged: LONGITUDINAL worse (speed +0.340, along +1.082), LATERAL better (heading -0.992, yaw rate -4.291),
TACTICAL worse (+1.681); STRATEGIC not computed on the aged grid (its engine controls fail there). Fresh: LONGITUDINAL and TACTICAL worse.

So fitting on every call does not beat RW with either fold draw. **RW stays the floor and option 1 (H-ST-BSM-1) stays first.** Its build
and tests are done; the suite step and training wait on free memory (the suite needs 14 GB free before each file, training 15 GB; the
dev box peaks near 12.5 GB because a kernel pool leak holds about 13 GB until a restart).
