# HEADDIAG_DS: do the 185-log SAFE-HEAD heads work as a veto on C1's unsafe picks? (DESCRIPTIVE diagnostic, not a decision read)
Evidence: MEASURED. T1 = navtest, C1's 64-proposal harness-exact table, 12,146 tokens / 136 logs, 336 zeroed picks (NC 138, DAC 198), base rate 2.77 %: `HEADDIAG_DS_T1.json` (`headdiag_ds.py`). T0 = navtrain out-of-fold, 11,813 tokens / 185 logs, rebuilt-cache labels (approximate, not harness-exact), 189 zeroed picks (NC 61, DAC 128), base rate 1.60 %: `HEADDIAG_DS_T0.json` (`headdiag_ds_t0.py`).
Definitions and estimator are headdiag.py's, unchanged: zeroed = shipped pick has NC=0 or DAC=0 and a passing alternative exists; p_fail = 1 - sigma(nc) sigma(dac) on the shipped pick; veto = switch to the best-agg32 proposal with p_fail <= tau; tau by 5-fold log CV (chosen on the other folds); CI = paired log-cluster bootstrap, 10,000 draws, seed 20260927. It answers "another draw of logs" only; one fit per seed, two seeds (s0, s1). dPDMS is x100.
Checks: navtest cache pick == C1 ship 12,146/12,146, cache logits == trk_c1 logits (max diff 0.0); run1-head cells reproduce HEADDIAG.json exactly (e.g. s0@2000 -0.0298, s1@2000 -0.0391, C1 veto -0.0255); T0 control: the five-fold re-fit (trainer's own HeadModel/fit, `ref/safehead_train.py`) reproduces `cv_select.json` per-step OOF PDMS with abs diff 0.0 for both seeds and all five steps.

## Headline
**No. 5x more fit data did not make the heads good enough for a veto.** AUC moved by about +0.005 to +0.007 (T1), precision at fixed recall is unchanged, and no T1 veto delta has CI-lo > 0.

## T1 detection (navtest, shipped pick; AUC of p_fail for zeroed vs not)
| arm | AUC zeroed | NC-zeroed only | DAC-zeroed only | P @ recall 0.25 / 0.5 / 0.75 |
|---|---|---|---|---|
| C1 (step 0) | 0.7633 | 0.6615 | 0.8285 | 11.5 / 8.1 / 5.5 % |
| run1 (35 logs), 8 cells | 0.7655-0.7690 | 0.662-0.672 | 0.825-0.836 | 11.9-14.4 / 7.9-8.9 / 5.5-6.0 % |
| DS185 s0 @250 / 500 / 1000 / 2000 | 0.7693 / 0.7702 / 0.7722 / 0.7738 | 0.664-0.673 | 0.832-0.839 | 11.9-13.2 / 8.4-8.9 / 5.5-5.8 % |
| DS185 s1 @250 / 500 / 1000 / 2000 | 0.7679 / 0.7708 / 0.7727 / 0.7757 | 0.669-0.674 | 0.831-0.841 | 11.8-13.1 / 8.6-9.0 / 5.4-5.9 % |
- AUC rises slightly and monotonically with steps, 0.768-0.776 against run1's 0.766-0.769 and C1's 0.763: about +0.005 on run1, +0.010 on C1. That is small and below the quoted bar for a "detector with new information" (AUC far above 0.76).
- Precision stays at 12-13 % at recall 0.25 and 8.4-9.0 % at 0.5 (flagging about 1,860-1,930 tokens, 15-16 % of all tokens). At recall 0.75 it is 5.4-5.9 %: the base rate is 2.77 %.
- The DAC side carries the signal (0.83-0.84); NC-zeroed picks are barely detected (0.66-0.67), and the new data did not improve that.

## T1 veto (5-fold log-CV tau; dPDMS x100 [95 % CI]; n switched / zeroed hit)
| arm | 250 | 500 | 1000 | 2000 |
|---|---|---|---|---|
| C1 | -0.0255 [-0.0567, -0.0013], 16 / 0 | | | |
| DS185 s0 | -0.0050 [-0.0272, +0.0162], 11 / 1 | 0.0000 [0, 0], 0 / 0 | -0.0537 [-0.1012, -0.0164], 45 / 3 | -0.0470 [-0.0927, -0.0116], 27 / 0 |
| DS185 s1 | -0.0782 [-0.1689, -0.0198], 251 / 1 | +0.0086 [-0.0243, +0.0435], 14 / 3 | -0.0066 [-0.0298, +0.0147], 9 / 2 | -0.0127 [-0.0334, -0.0003], 6 / 0 |
| run1 s0 | -0.0656 [-0.1528, -0.0116], 209 / 0 | -0.0241 [-0.0593, +0.0090], 26 / 3 | -0.0173 [-0.0422, -0.0008], 9 / 0 | -0.0298 [-0.0607, -0.0031], 26 / 1 |
| run1 s1 | -0.0642 [-0.1525, -0.0068], 219 / 0 | -0.0876 [-0.1754, -0.0237], 243 / 2 | -0.0073 [-0.0228, 0.0000], 1 / 0 | -0.0391 [-0.0811, +0.0007], 40 / 3 |
- **No cell has CI-lo > 0.** 6 of 8 DS185 cells have a point estimate at or below 0 and 5 of 8 are separated worse. The two positive points (+0.0086 s1@500, and 0.0000 with no switches) are indistinguishable from 0.
- The veto rarely finds its target: at most 3 zeroed hits per cell, in 6 to 251 switches. The tau selected by CV is mostly 1.0 (no switching) or 0.5. In-sample best tau gains at most +0.011 (NOT a result), against the +2.34 perfect-detector ceiling (VETODIAG).
- EP falls in the 2000-step arms (separated in the run1 doc); not re-tabulated here beyond the JSON (`veto_oof.ep`).

## T0 (navtrain out-of-fold, 185 logs; labels approximate)
Caveat: the heads are out-of-fold (each fold head never saw that fold's logs), but C1 itself was trained on navtrain, so C1's own p_fail, agg32 ranking and the zeroed set are in-sample for C1. Read the C1 row as an upper reference, not as C1's field performance. Hence also the higher AUC than T1.
| arm | AUC zeroed (NC / DAC) | P @ recall 0.25 / 0.5 / 0.75 | veto dPDMS x100 [CI], n switched / hit |
|---|---|---|---|
| C1 | 0.8869 (0.806 / 0.922) | 27.9 / 15.1 / 7.1 % | -0.0129 [-0.0339, -0.0002], 7 / 0 |
| DS s0 @250 | 0.8832 | 27.3 / 13.7 / 7.1 % | **+0.0446 [+0.0001, +0.0954], 54 / 10** |
| DS s0 @500 | 0.8862 | 28.7 / 15.1 / 7.1 % | -0.0116 [-0.0322, 0.0000], 3 / 0 |
| DS s0 @1000 | 0.8838 | 24.9 / 14.7 / 7.3 % | -0.0089 [-0.0309, +0.0113], 15 / 0 |
| DS s0 @2000 | 0.8862 | 25.3 / 14.4 / 8.0 % | +0.0118 [-0.0325, +0.0571], 48 / 10 |
| DS s1 @250 | 0.8845 | 28.9 / 13.6 / 6.9 % | -0.0128 [-0.0363, +0.0090], 15 / 0 |
| DS s1 @500 | 0.8822 | 26.7 / 14.3 / 7.0 % | -0.0372 [-0.0753, -0.0044], 24 / 2 |
| DS s1 @1000 | 0.8827 | 25.8 / 13.1 / 7.3 % | -0.0274 [-0.0624, +0.0030], 26 / 1 |
| DS s1 @2000 | 0.8844 | 24.6 / 15.0 / 7.6 % | -0.0312 [-0.0833, +0.0081], 43 / 2 |
- Possible and done without new labels: the 185-log cache carries `tr_*` labels for all 64 proposals, and the fold heads were not saved, so each was re-fit with the trainer's own code and checked against `cv_select.json` (diff 0.0).
- OOF heads detect no better than C1's own logits (AUC 0.882-0.886 against 0.887); precision at recall 0.25 is 25-29 % against C1's 28 %.
- One cell has CI-lo > 0: s0@250, +0.0446 [+0.0001, +0.0954], 10 zeroed hits in 54 switches, but 28 switches are PDMS-worse against 14 better. It is not replicated by s1@250 (-0.0128) or by any other step, and the lower bound is 0.0001. Treat as noise: the rig's own seed-to-seed spread exceeds it, and the bootstrap is blind to training variance (CLAUDE.md H-ESTIM-SEED-1: a 9.5 % false-positive rate for "separated"; 1 of 8 T0 cells is within that rate). Magnitude: +0.04 PDMS points, against a +2.3 ceiling.
- T0 and T1 disagree in sign on the best cell, which is itself evidence that nothing is being detected beyond noise.

## Against DAC_SENSITIVITY (`vetodiag/DAC_SENSITIVITY.md`, i.i.d.-error checker)
At 50 % recall on the shipped pick (miss rate 0.5) the DS185 heads flag 15-16 % of all tokens (false alarm rate about 0.15). The i.i.d. table needs, for a gain of +0.17 to +0.30 PDMS points, a miss rate of 0.5 on the TRACKED trajectory with false alarms at most 0.20; for the planned proposal, a gain of +0.09 to +0.17 needs a miss rate of 0.25 or better. The heads are at e_miss 0.5 to 0.75 with e_fa 0.05 to 0.15, on the planned proposal, and score the shipped pick only. The realised OOF veto is -0.047 to +0.009 (T1), so it falls below even the weakest tabulated operating point. Two reasons are visible but not isolated here: (1) this veto picks the replacement among proposals whose own p_fail is noisy (the table's checker cleans the alternatives exactly), and (2) the real errors are correlated within a token (the table's caveat).

## Implication (descriptive)
Five times more fit data raised AUC by about +0.005 and left precision unchanged: the heads detect slightly more misses (the OOF safety-miss rate falls 0.0350 to 0.0251 when they RE-RANK) but do not isolate C1's unsafe picks well enough for a veto to pay. A veto needs a detector with a different information source, not more data on C1's features (consistent with HEADDIAG and VETODIAG).
Escalation for the MM: nothing needs a decision; this closes the veto-on-SAFE-HEAD line on the T1 read. A pre-registration on these heads is not supported.

## Manifest (all under E:/Projects/TanitAD-artifacts/headdiag_ds/)
HEADDIAG_DS.md, HEADDIAG_DS.json (merged), HEADDIAG_DS_T1.json, HEADDIAG_DS_T0.json, headdiag_ds.py, headdiag_ds_t0.py, t1.log, t0.log, ref/safehead_train.py (sha256 a19892df..., refe/ at 15170090), ref/safehead_data.py (sha256 371a3f4a...). No git action; nothing outside this folder written; no GPU; no deletions.
