# L7-NS-1 Stage A result -- adding A1's per-candidate refine query q (scene cross-attended) to the re-ranker: WEAK

Master Mind, 2026-12-04. Prereg `../../l7ns1/PREREG_L7NS1_QRERANK.md` (sealed 4141556b, sha256 ec60e387...) + `AMENDMENT-1`
(landed 3efaa9e4 BEFORE any q existed; Q1 checks the PRE-graft head input). Code `../../l7ns1/code/l7ns1_rerank.py` (with the
memory fix banked in this landing: gc after building X, and a MemoryError retry around the HGB fit; `tests/test_mem_retry.py`),
run by `verdict/run_full.sh` on the dev box 2026-12-03T21:15:51Z-2026-12-04T00:16:54Z (wall 10,833 s). Two earlier launches
died before any outcome (OOM twice in the fit, then a full E: drive); neither wrote a verdict.

**Tier:** T1-family NAVSIM v1.1 PDMS, non-reactive open loop, Stage A pilot on the 2,089-token navtrain selection sample
(30 logs) on which A1 was chosen; not a navtest number. Interval: log-cluster bootstrap over 30 logs (B 2000, seed 0), answering
"another draw of LOGS" only; blind to training and inference variance (H-ESTIM-SEED-1).

## Outcome: WEAK (every G > 0 and one lower bound > 0, but not PASS); every control PASS

| cell (training seed, inference seed) | G = mean(PDMS(pick) - PDMS(own)) x100 | interval | captured share G / H | picks changed | G1 - G0 vs L7-NS-0 [interval] | q-only G [interval] |
|---|---|---|---|---|---|---|
| train0, s0 | +0.7716 | [-0.6352, +2.2582] | 0.077 | 84.0 % | +0.51 [-0.15, +1.31] | +0.38 [-0.89, +1.90] |
| train0, s1 | **+1.4075** | **[+0.2448, +2.6352]** | 0.138 | 86.0 % | +0.88 [-0.22, +2.06] | +0.27 [-1.16, +1.88] |
| train1, s0 | +1.0018 | [-0.3386, +2.3247] | 0.100 | 85.6 % | **+1.36 [+0.14, +2.85]** | +0.26 [-1.10, +1.95] |
| train1, s1 | +0.6742 | [-0.6341, +1.9441] | 0.066 | 89.0 % | +0.14 [-0.90, +0.99] | +0.74 [-0.63, +2.34] |

Mean G over the four cells +0.96. PASS needed all four G >= +1.0, every lower bound > 0 and G > 2 x max(F_train, F_inf); it
fails all three. Floors: F_train 0.230 (s0) / 0.733 (s1); F_inf 0.636 (train 0) / 0.328 (train 1), so every cell's G is within
about 2x its own seed floor. Own-score-only baseline: G -0.40 / -0.04 / -0.56 / -0.08.

**Where it goes (pick - own, x100):** TTC **+3.97 / +4.36 / +4.12 / +3.88**, NC +1.01 / +0.93 / +1.22 / +0.77, DAC 0.00 / +0.53 /
+0.19 / +0.05, EP **-2.69 / -1.95 / -2.48 / -2.49**, comfort 0. The same safety-for-progress trade as L7-NS-0, but now with a net
gain: q buys about 1 PDMS more TTC than the scene-free features did, at a similar EP cost.

## Controls (`verdict/L7NS1_VERDICT.json` -> controls; all PASS)
Q1 (AMENDMENT-1, pre-graft form) the dumped q is the input of A1's emitting head on every token, and Q1-MUT (rows permuted) fails
it; Q2 the tapped roll's fans equal the banked E-NS-HEAD fans bit for bit (sha256 bound); Q3 q is [2,089 x 149 x 384], finite,
same d across seeds, tokens in fan order; C1 (one_hot(sel_idx)) G 0.0 exactly on 2,089 / 2,089, both seeds; C1-MUT G -85.0 /
-84.8; C2 oracle reproduces H within 1.1e-05 / 2.2e-05; C3 5 log-disjoint folds (6 logs each), every token held out once; C4 407
features = the 23 sealed + 384 q columns in order, and the deliberate-leak arm reaches G 9.96 of H 9.97 (ratio 0.999 > bar
0.8); C5 2,089 tokens x 149 candidates, scores complete. Diagnostic: the sealed L7-NS-0 C1 (predictions := sel_score) still
fails as that amendment documents (1,914 / 1,907 picks equal own).

## Four families: the training-seed-0 pick vs own, against the human log
`families/families_l7ns1_minus_own_s{0,1}.json` / `.log`, run on the pod by `pod_l7ns1_fam.sh` (seams by `l7ns0_mkseam.py`
unchanged; its internal arm label reads L7NS0_*), paired log-cluster bootstrap over 30 logs; the families tool's controls P1 / P2
/ P3 PASS on both seeds. 1,754 of 2,089 picks differ from own at s0. **Every computable row is separated WORSE (the pick is
further from the human log than A1's own pick):**

| family | metric | s0 | s1 |
|---|---|---|---|
| ADE | ade_m / fde_m | +0.326 [0.259, 0.392] / +0.741 [0.576, 0.901] | +0.291 [0.244, 0.334] / +0.632 [0.513, 0.739] |
| LONGITUDINAL | speed MAE m/s / along-track m / accel MAE m/s2 | +0.197 / +0.312 / +0.133 (all separated) | +0.168 / +0.276 / +0.123 (all separated) |
| LONGITUDINAL | distance keeping | UNAVAILABLE (no lead-agent track on the NAVSIM bridge, n 0; a work item) | same |
| LATERAL | cross-track m / heading deg / yaw rate rad/s / curvature 1/m | +0.053 / +0.62 / +0.0128 / +0.0054 (all separated) | +0.049 / +0.60 / +0.0122 / +0.0050 (all separated) |
| TACTICAL | traj lat correct / lon correct | -0.024 [-0.034, -0.014] / **-0.051** [-0.077, -0.027] | -0.013 [-0.024, -0.003] / **-0.053** [-0.081, -0.027] |
| STRATEGIC | -- | UNAVAILABLE (NAVSIM scores no strategic decision; the bridge exports none, n 0) | same |

So the PDMS gain (+0.77 / +1.41 at training seed 0) comes from picks that drive LESS like the human and make less progress
(EP down, TTC up). PDMS rewards that trade on this sample; the human-log families do not. Both are reported; neither decides
the outcome (the prereg's beside item).

## Reading and next lever (Rule Zero)
q carries usable scene signal: adding it to the fan features moves G from about +0.24 (L7-NS-0's mean) to +0.96, with one cell
separated above 0 and one paired cell separated above L7-NS-0. But a SAMPLE-sized scorer (1,500-1,900 training tokens per fold
for 407 features) captures only 7-14 % of the headroom, and the gain sits inside the seed floors. q alone (no fan features) is
weaker (+0.26..+0.74, none separated), so the two inputs are complementary. The prereg's own reading of a non-PASS applies: this
bounds what a sample-sized scorer can do, not what a train-bank scorer can. **Next (committed step 2): the same re-ranker family
trained on a navtrain-TRAIN fan bank, evaluated on this held-out sample with L7-NS-1 as its baseline. Scoped
(`mm/x2pod/l7ns2_scope/STEP2_SCOPING.md`): A1's training pool is 99,824 tokens / 1,154 logs with its frames on Thor; the bank is
built on the dev box from A1's own v2ep frames, 5,000 tokens first, with a pre-registered in-sample check (A1's fans on its own
training tokens vs on this held-out sample) before any fit.** No navtest read (WEAK).

## Disclosures
* One A1 training seed (H-ESTIM-SEED-1); winner's curse: A1 was chosen on this sample (favours own).
* The first two launches OOMed inside the HGB fit and the third died on a full E: drive; the memory fix (drop the raw q after X
  is built, gc, retry a MemoryError fit from scratch up to 30 times) changes no numbers: a retried fit is the same seeded fit.
