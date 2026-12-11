# PREREG_L2_ATTR: which block of O's input carries the coming speed change?

MM, 2026-12-08. Frozen before any dump of these blocks exists. H-ST-L2PROBE-1 found that h, O's whole read, carries the logged 6 s speed change beyond own kinematics: dR2 0.308 [0.202, 0.409]. h mixes the camera scene tokens, the nav token, the speed-limit token, S's checkpoint token, T's `code` and the ego and age tokens. Option B of the L2 card must read a source that is admissible at inference: vision, nav or limit (all inference inputs). It must never read the situation classifier's output. This read names which block carries the signal.

## Dump (CPU, T6_s0 and T6_s1, the same aged P30 argvs and windows as `repr/REPR_T6_s*.npz`)
- `l2/attr_replay.py` is `repr/repr_replay.py` with one added forward-pre-hook on `V8FMini.read_o`. The hook is armed at the same moment as the head_o hook: the first main tick after the final pre-roll re-base.
- It records, per window:
  - `cond` [n, n_tok, d]: the stacked conditioning tokens O reads, v8f_mini.py:983-987, in order ego, nav, lim, ck, code, age;
  - `scm` [n, d]: the mean of the valid scene tokens (`sc` over `~pad`);
  - `feat` (h), as before.
- A 3-clip smoke runs first. The full dump starts only if the smoke shows these shapes, finite values, and smoke `feat` equal to the banked `feat` for its windows (max abs diff ≤ 1e-3).

## Target, baseline, estimator
These are exactly as in PREREG_L2_PROBE.md (sha256 8a032a66):
- target y6;
- own kinematics `kin`;
- ridge with 5-fold GroupKFold by episode and alpha from an inner 4-fold GroupKFold on the training fold;
- paired episode-cluster bootstrap of the fixed out-of-fold predictions, B 2000, rng 0;
- seeds averaged.

Statistic per block X: dR2_X = R2_oof(kin + X) − R2_oof(kin).

## Primary and names (fixed now)
Primary: X = scene (`scm`), the summary a vision-only head can read.

| name | condition |
|---|---|
| **SCENE-CARRIES** | dR2_scene lower CI ≥ 0.05 and each seed ≥ 0.05 |
| **SCENE-BLIND** | dR2_scene upper CI < 0.02 |
| **UNRESOLVED** | otherwise |
| **BLOCKED** | any control fails |

Beside (names nothing, reported with CIs):
- dR2 for nav, lim, ck and code;
- dR2 for all blocks together;
- the leave-one-block-out drop R2(all) − R2(all without X) for each block.

## Controls (each must pass, else BLOCKED)
- C1: the scene block with the block-permuted target (rng 1) gives R2_oof ≤ 0.02 for both seeds.
- C2: the ego token gives own speed now at R2_oof ≥ 0.90 for both seeds.
- C3: the scene block plus one planted column `y6 + N(0, sd(y6))` (rng 2) names SCENE-CARRIES.
- C4: the window keys equal the banked REPR keys; all arrays are finite; there are 1271 windows per seed; and the new `feat` matches the banked `feat` (per-seed max abs diff ≤ 1e-3; if larger, the median per-window cosine must be ≥ 0.9999 and the read states the difference).

## Meaning (committed)
- **SCENE-CARRIES**: option B reads the scene summary. That is vision only, admissible under the vision-only inference rule. The card builds the surveyed B (a zero-init head on scene tokens, dv_hat * t along x after the prior).
- **SCENE-BLIND**: the mean scene summary does not carry it.
  - If nav or code carries it in the beside reads (lower CI ≥ 0.05), the card says so. A nav-carried gain is optimistic by construction on PhysicalAI, because the route comes from the ego's own future path. A code-carried signal is T's own decision, which O already reads and does not use.
  - B then reads h, O's whole read, and the card says that a mean-pooled scene summary was blind. A negative from a linear probe on a mean is not a negative about learnability.
- **UNRESOLVED**: B reads h, and the card states the scene result as inconclusive.
- In every case this names nothing about driving. Tier: T1-kin aged replay features, T6.

## Stated guess (HYPOTHESIS)
nav and code carry most of the signal; dR2_scene between 0.02 and 0.15, so UNRESOLVED or SCENE-CARRIES.
