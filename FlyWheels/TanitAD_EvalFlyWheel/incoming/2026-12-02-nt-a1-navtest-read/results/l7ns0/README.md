# L7-NS-0 Stage A result -- a re-ranker over A1's own fan outputs, with no scene input, recovers none of the headroom: FAIL

Master Mind, 2026-12-03. Prereg `../../l7ns0/PREREG_L7NS0_RERANK.md` (sealed ddcd7a63) + `AMENDMENT-1` (sha256 7f24a66b..., landed
2d5e5de8 BEFORE this read; C1's identity predictor = one_hot(sel_idx)). Code `../../l7ns0/code/l7ns0_rerank.py`, run by
`run_full.sh` on the dev box 2026-12-03T19:14:31Z-19:17:03Z.

**Tier:** T1-family NAVSIM v1.1 PDMS, non-reactive open loop, Stage A pilot on the 2,089-token navtrain selection sample
(30 logs) on which A1 was chosen; not a navtest number. Interval: log-cluster bootstrap over 30 logs (B 2000), answering
"another draw of LOGS" only.

## Outcome: FAIL (a cell has G <= 0 and no cell's lower bound is above 0); every control PASS

| cell (training seed, inference seed) | G = mean(PDMS(pick) - PDMS(own)) x100 | interval | captured share G / H | picks changed |
|---|---|---|---|---|
| train0, s0 | +0.2664 | [-0.8294, +1.4134] | 0.027 | 87.5 % |
| train0, s1 | +0.5315 | [-1.0399, +2.2611] | 0.052 | 90.9 % |
| train1, s0 | **-0.3533** | [-1.4296, +0.7016] | -0.035 | 88.2 % |
| train1, s1 | +0.5336 | [-0.7667, +1.9659] | 0.052 | 91.2 % |

Floors: F_train 0.620 (s0) / 0.002 (s1); F_inf 0.265 (train 0) / 0.887 (train 1). Own-score-only baseline (the same model on
feature 1 alone): G -0.40 / -0.04 / -0.56 / -0.08, two cells separated BELOW 0.

**Where it goes (pick - own, x100, per cell):** EP **-2.57 / -2.75 / -3.07 / -2.59**, TTC **+2.97 / +3.30 / +2.30 / +3.30**,
NC +0.96 / +0.62 / +0.72 / +0.96, DAC -0.10 / +0.24 / -0.43 / 0.00, comfort 0. The re-ranker learned SAFETY (fewer TTC/NC
failures) and paid for it in PROGRESS, net about zero, while moving ~90 % of A1's picks.

## Controls (`verdict/L7NS0_VERDICT.json` -> controls; all PASS)
C1 (AMENDMENT-1) pick == own on 2,089 / 2,089 and G 0.0 exactly, both seeds; C1-MUT G -85.0 / -84.8, 0 picks equal own;
C2 oracle G reproduces E-NS-HEAD's H within 1.1e-05 / 2.2e-05; C3 5 log-disjoint folds, every token held out once; C4 the
feature list as sealed + the deliberate-leak arm reaches G 9.96 of H 9.97 (the pipeline can use a feature that carries the
answer); C5 2,089 tokens x 149 candidates, scores complete. Diagnostic: the sealed C1 (predictions := sel_score) FAILS as
AMENDMENT-1 documents: 1,914 / 1,907 picks equal own, G -0.19 / -0.21.

## Four families: the training-seed-0 pick vs own, against the human log (paired log-cluster bootstrap, 30 logs)
`families/families_l7ns0_minus_own_s{0,1}.json` / `.log`, run on the pod by `pod_l7ns0_fam.sh` (seams by `l7ns0_mkseam.py`).
**Every computable row is separated WORSE, except TACTICAL lat at s1, whose interval touches 0 (upper bound 0.000)**:

| family | metric | s0 | s1 |
|---|---|---|---|
| ADE | ade_m / fde_m | +0.242 [0.203, 0.280] / +0.537 | +0.247 [0.210, 0.285] / +0.528 |
| LONGITUDINAL | speed MAE m/s / along-track m / accel MAE | +0.142 / +0.226 / +0.099 | +0.136 / +0.227 / +0.095 |
| LONGITUDINAL | distance keeping | UNAVAILABLE (no lead-agent track on the NAVSIM bridge, n 0; a work item) | same |
| LATERAL | cross-track m / heading deg / yaw rate / curvature | +0.048 / +0.47 / +0.0075 / +0.0029 | +0.054 / +0.55 / +0.0094 / +0.0035 |
| TACTICAL | traj lat correct / lon correct | -0.004 [-0.008, -0.001] / **-0.068** | -0.007 [-0.015, 0.000] / **-0.067** |
| STRATEGIC | -- | UNAVAILABLE (NAVSIM scores no strategic decision; the bridge exports none, n 0) | same |

## Reading and next lever (Rule Zero)
The FAIL eliminates ONE channel: A1's own selection scores + candidate geometry, with a pure argmax. The sub-scores say why: it
cannot tell when extra progress is safe (EP and TTC trade one for one), which is a question about OTHER AGENTS, i.e. scene
context. The prereg's FAIL row reads "the headroom is not reachable from A1's outputs alone"; that is scoped to the 23
features it was given, and A1 has a richer output it was not given: the refine decoder's per-candidate query `q` [149 x d]
(`stack/tanitad/refs/refc.py:2347-2357`), cross-attended to the BEV map, the agents and the scene, which is what A1's own
`conf_head` reads. **Next: L7-NS-1, the same pilot with `q` dumped from A1 on the pod's sample frames (zero training, pod GPU
~20 min) as the scene-conditioned input; prereg sealed before any `q` is dumped.** The committed step 2 (a navtrain-TRAIN
bank) follows on Thor after E3.

## Disclosures
* AMENDMENT-1 changed C1's predictor only, after the build smoke (fold 0, 500 training tokens, never an outcome) had printed
  G 3.34 / 1.33 / 4.84 / 2.36; the full read's G is far lower, so fold 0 is not representative of the 5-fold read.
* One A1 training seed (H-ESTIM-SEED-1); winner's curse: A1 was chosen on this sample (favours own).

## Files
`verdict/` L7NS0_VERDICT.json, read.out, run.log, run_full.sh, `picks_train{0,1}_s{0,1}.npz`; `families/` the four-family JSON
and logs, the two pick seams (sha256 in mkseam logs), mkseam logs, the families tool as run (`.l7ns0.py`), pod_l7ns0_fam.out,
md5 lists (pod = local).
