# PREREG: L2 option B-hd, the L2B speed head at T9's dose (H-ST-BHD-1, MM, frozen 2026-12-10)

Frozen before any B-hd training, rollout, replay or statistic. PI go 2026-12-10 ("B-hd (head at dose 0.5)") on
`next_recov/PI_CARD_L2B_AFTER.md`, option 1. Base design: `PREREG_L2_B.md` + AM1-AM3 (same mechanism, estimator and read port);
every difference from it is listed under "Changes from PREREG_L2_B".

## Why (MEASURED; registry rows H-ST-L2B-1, H-ST-DOSE-1)
* L2B (head on, dagger-p 0.1, control T6): B-NO-EFFECT, D_B -0.035 m [-0.108, +0.037], seeds +0.022 / -0.092, controls pass
  (`next_recov/l2b/RESULT_L2B.json`).
* The trained L2B head is near-silent (MEASURED diagnostic, not pre-registered, `next_recov/l2b/diag/DIAG_DVHAT.json`): median
  |dv_hat| 0.019 / 0.013 m/s against a median speed gap |dv| of 1.33 / 1.29 m/s, a ratio of 0.0143 / 0.0101.
* At `--dagger-p 0.1` about 9 % of training rows start from the model's own state (294 of 3,200 per log interval), the only rows
  where the gap exists. The head has no loss of its own.
* T9 (dagger-p 0.5, label speed_v1, control T6) is the only lever that moved the aged along excess: D_T9 -0.542 m
  [-0.828, -0.285], seeds -0.547 / -0.536 (`next_recov/dose/RESULT_DOSE.json`).
Question: does the head speak, and lower the excess beyond T9, when it trains at T9's dose?

## Mechanism (unchanged code: tree `F:/TanitAD-scratch/rollhist/deepbank/tree_l2b`)
As PREREG_L2_B: `plan = upsample_prior(p30) + res + (dv_hat * t, 0)`, `dv_hat = along_head(h)`, MLP(fl, d, 1) on O's read h, last
Linear zero-initialised, built last in a forked CPU RNG; no label and no loss term of its own. Files `stack/tanitad/models/v8f_mini.py`
sha256 `976803ae...`, `stack/scripts/v8f_mini_train.py` `1a815f22...`; tree manifest `c81acc5a...`. tree_l2b = tree_recov + the head
patch; T9 trained on tree_recov, so T9's argv runs on tree_l2b and, with the head off, builds T9's model (R4 of PREREG_L2_B).

## Reachability (each must pass before a launch; any failure is a launch blocker)
* R1-R5 of PREREG_L2_B carry over (code unchanged; `stack/tests/test_v8f_along_head.py` 13 passed on tree_l2b).
* R6 a launch-gate PASS token per arm, bound to the commit, argv and data manifests, minted by the kit's checker (kind BHD), never by
  hand. G-EVAL, G-CKPT and G-SUITE: kit10's records on tree_l2b are reused only if the tree manifest on disk still equals the one they
  name (`c81acc5a...`); otherwise they are re-run.
* R7 (new) the GPU smoke on the REAL B-hd argv (dose 0.5, label speed_v1) carries `along_head_probe` pass (identity 0.0, bias reach,
  loss gradient on the last layer > 0, y-axis and prior controls exactly 0.0) and G-LIVE with every tensor alive.

## Arms (argv of record fixed from source)
`BHD_sK` (K = 0, 1) = `T9_sK`'s argv of record (`C:/Users/Admin/lever3/runs/T9_sK/argv.json`) with exactly two changes: `--out` ->
`C:/Users/Admin/lever3/runs/BHD_sK/train`, and `--along-head on` appended. So: init UE_sK, 3,000 steps, lr 1e-4, warmup 100, dagger
p 0.5 with label speed_v1 on T6's deep bank (ticks 1, 2, 3), w_acc 49.6969, the same seed, union and data. Tree `tree_l2b`.
Control: `T9_sK`. BHD - T9 isolates the head at T9's dose and label.

## Control side: T9 re-rolled (T9r)
T9's banked rollout dumps and replay records were deleted on 2026-12-08 as re-creatable (`DELETIONS.log`, the line stamped
2026-12-08T07:56:30Z). They are re-created today: `T9r_sK` = T9_sK's checkpoint rolled through `read_tree_l2b` (head off by its
checkpoint config) with the dose read's rollout argv for T9 (`next_recov/dose/dose_roll.py`, aged P30 `RR50E1P30` and fresh `RR50E1`),
only tree, tag and output paths changed; then the two CPU replays of the aged runs (`next_recov/offset_replay.py`) ->
`REC_T9r_sK.npz`. Both arms are therefore rolled in the same environment by the same tree.

## Primary
`D_HD = mean_w (along_excess_w(BHD) - along_excess_w(T9r))`, aged P30, readout K, own-pose cells, the along excess exactly as the L2B
read computes it (`next_recov/l2b/l2b_read.py`), paired by (seed, window), seeds pooled, episode-cluster bootstrap over the 141
episodes, B 2000, rng 0, 95 % percentile. Floor F = 0.248 m (T6 training-seed spread, H-ST-STATEPART-2, as in D1 and L2B). Tier
T1-kin/hb0.2. The interval answers the episode question; F stands in for the training-seed question.

| name | condition |
|---|---|
| HD-LOWERS | upper CI < -1.0 m, AND D_HD < -F, AND both per-seed D below 0 |
| HD-NO-EFFECT | the whole CI inside (-1.0, +1.0) m |
| HD-RAISES | lower CI > +1.0 m |
| UNRESOLVED | otherwise |
| BLOCKED | a control fails |

## Secondary (registered; names the head's state and, with the primary, the next arm)
`dvhat_replay.py` (`next_recov/l2b/diag/`, the L2B diagnostic, unchanged) on each BHD arm's aged primary argv, the first 20 grid
clips (`--max-windows 20`), every model call. `r_K = median |dv_hat| / median |dv|`, with dv the speed offset at the final pre-roll
re-base (own minus logged, m/s) over all windows of the arm's own replay record `REC_BHD_sK.npz` (as `gap_stats.py`).
| head name | condition |
|---|---|
| HEAD-SPEAKS | r >= 0.25 on both seeds |
| HEAD-SILENT | r < 0.05 on both seeds |
| HEAD-PARTIAL | otherwise |
For reference, L2B reads r 0.0143 / 0.0101 under this rule (HEAD-SILENT; diagnostic, not pre-registered).

## Controls (any failure makes the primary name BLOCKED)
* C1 reproduction: T9r against T6's banked dumps reproduces the dose read's per-seed D_T9 (-0.5472, -0.5363) within |diff| <= 0.05 m
  on each seed. Its D_T9r, interval and both differences are reported.
* C2 each BHD arm's GPU-smoke selfcheck carries `along_head_probe` pass on the real argv (R7).
* C3 after training each BHD arm's `along_head.2.weight` is non-zero, every `along_head.*` parameter has optimiser state, and the
  checkpoint loads strictly into `read_tree_l2b`.
* C4 the BHD rollouts' window keys equal T9r's (and T6's).
* C5 each BHD rollout argv equals T9r's except checkpoint, tag and output paths (`ARGV_DIFF.json`).
* P0 this file carries its frozen sha256; a mismatch is BLOCKED.

## Blind reads (conditional)
Run only when the primary reads HD-LOWERS; they set the wording of a lowering and nothing else. Definitions as PREREG_L2_B AM1:
camera-frozen (`--scene frozen`) and band-off (`--limit off`), both arms (BHD and T9r) re-rolled aged P30 under each mode, `D^X`
paired, `S_X = 1 - D^X / D_HD`, the same wording rules (camera-carried only if S_cam lower CI > 0.5; "needs the band channel" if
S_band lower CI > 0.5; the card always states the head was trained with the logged band and route as inputs). Under any other name
they are not run, and the report says so.

## Beside (reported with every name, never decisive)
The four families BHD - T9r, aged and fresh, STRATEGIC in full; the fresh guard (every fresh four-family cell where BHD is separated
worse than T9r, with value and interval); beta on dv * t_k for BHD, T9r and L2B; BHD - T6 on the along excess (T6's banked dumps);
T9r's own seed spread; the sign of mean dv_hat against the sign of -mean dv per seed.

## Meaning (committed)
| primary | head | next |
|---|---|---|
| HD-LOWERS | any | the lever is found at dose 0.5: wording per the blind reads, the fresh guard; then a third seed and a camera-only head (B-v) as the admissibility check (each needs a PI go) |
| HD-NO-EFFECT | HEAD-SILENT | the plan loss does not train the head even at dose 0.5: next B-s, the head's own supervised loss toward the recovery speed (needs a PI go) |
| HD-NO-EFFECT | SPEAKS or PARTIAL | the head speaks but a linear speed offset does not lower the excess: next B-s or a per-knot head (PI card) |
| HD-RAISES | any | report it; next B-s (PI card) |
| UNRESOLVED | any | a third seed for both arms (needs a PI go) |
| BLOCKED | - | fix the failed control and re-read; no new training |

## Stated guess (HYPOTHESIS, written now)
HEAD-PARTIAL (r between 0.05 and 0.25 on at least one seed); D_HD between -0.1 and -0.6 m, so HD-NO-EFFECT is the most likely name.

## Cost (ESTIMATED from T9: 1,320 s and 1,162 s per 3,000-step arm)
Dev-box GPU about 0.7 h for 2 smokes and 2 arms under the shared lock. CPU: 4 T9r rollouts + 2 replays, 4 BHD rollouts + 2 replays,
C1, 2 dv_hat replays and the read, about 5-7 h under the memory gate; the 8 blind rollouts + 8 replays only after an HD-LOWERS.

## Changes from PREREG_L2_B (all before any data)
1. Base argv T9 (dose 0.5, label speed_v1) in place of T6 (dose 0.1, no label); control T9 in place of T6.
2. The control side is re-rolled today (T9r), because T9's dumps and replay records were deleted as re-creatable; C1 becomes a
   reproduction of the dose read's per-seed D_T9 (the L2B C1 / C1-full design compared against those deleted dumps).
3. The dv_hat read, a diagnostic after L2B, is now a registered secondary with three head names.
4. The blind reads run only after an HD-LOWERS (they decide only the wording of a lowering).
