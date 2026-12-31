# PREREG: L2 option B-s, the along head's own supervised loss at T9's dose (H-ST-BS-1, MM, frozen 2026-12-10)

Frozen before any B-s training, smoke, rollout, replay or statistic. PI go 2026-12-10 ("Yes, run B-s") on
`next_recov/PI_CARD_BHD_AFTER.md`, option 1 (W 1.0, swap windows). Base design: `PREREG_L2_BHD.md` (sha256 7705a553..., same
estimator, read port and control); every difference from it is listed under "Changes from PREREG_L2_BHD".

## Why (MEASURED; registry row H-ST-BHD-1, `next_recov/bhd/RESULT_BHD.json`)
* B-hd (the along head at dose 0.5, control T9r): HD-NO-EFFECT, D_HD +0.0146 m [-0.0529, +0.0814], seeds +0.0122 / +0.0170;
  controls P0, C1-C5 pass.
* The head is silent: r = median |dv_hat| / median |dv| = 0.0187 / 0.0213 (HEAD-SILENT). It points the right way (mean dv_hat
  +0.020 / +0.044 m/s against -mean dv +0.466 / +0.222 m/s) and says about 2 % of the gap. Five times the dose (L2B r 0.014 / 0.010)
  barely moved it.
* The committed next step for HD-NO-EFFECT + HEAD-SILENT was B-s: the plan loss does not train the head; give it its own target.
Question: when the head is told the recovery speed directly, does it speak, and does the aged along excess fall beyond T9?

## Mechanism (tree `F:/TanitAD-scratch/rollhist/deepbank/tree_bs`, manifest `d5ed2cac2f80d891...`)
tree_bs = tree_l2b + one patched file and one new test (`next_recov/bs/TREE_BS_DIFF.json`, `kit12/records/TREE_OK_BS.json`):
`stack/scripts/v8f_mini_train.py` sha256 `53c953b997a66052...` (tree_l2b `1a815f2250c316d0...`), new
`stack/tests/test_v8f_along_sup.py` `9be49cfa13de59a6...`; the model file `stack/tanitad/models/v8f_mini.py` is unchanged
(`976803aeb83fd895...`), so the head is B-hd's: `plan = upsample_prior(p30) + res + (dv_hat * t, 0)`, `dv_hat = along_head(h)`.
The new term (trainer only, `next_recov/bs/SCOUT_BS.md` section 3):
`total += W * masked_mean(smooth_l1(dv_hat, dv_tgt))`, own log key `along_sup`, rows counted in `along_sup_n`.
* `dv_tgt` = the logged speed at NOW (`kin3[:,0]` taken before any stage) minus the row's own speed at NOW after the DAgger swap
  (the bank record's `kin3[:,0]`, `v8f_dagger.py:618`) = -dv of the read (`offset_replay.py:61` -> `pre_offsets`), m/s.
* Windows `swap`: only the DAgger-swapped rows (about 40 % of a batch at dose 0.5) carry the term; unswapped rows are masked.
* smooth_l1 beta 1.0 m/s (torch default). W = 1.0.
* The label never enters a model input (test `test_c_the_label_never_enters_a_model_input`; the head's input is O's read h).
  Labels may use ego and the logged future (PI ruling 2026-08-03); inference is unchanged.
* **Design choice, pre-registered now:** the term back-propagates through h into O's trunk as well as into the head (as built).
  The lever under test is the target signal, not the head in isolation. A head-only (`h.detach`) arm is not built; it is the
  attribution follow-up if B-s lowers the excess.
* At W 0.0 the trainer equals the L2B trainer bit for bit (test a); 24 tests pass; 7 of 7 build mutants caught
  (`next_recov/bs/MUTANTS_RESULT_BS.txt`).

## Reachability (each must pass before a launch; any failure is a launch blocker)
* R1-R5 of PREREG_L2_B carry over for the head (`test_v8f_along_head.py` 13 passed on tree_bs).
* R6 a launch-gate PASS token per arm, bound to the commit, argv and data manifests, minted by kit12's checker (kind BS,
  `C-BS-PINS`: both flags NAMED in the argv with W and K exactly, G-DVB read from the BUILT run's `levers.along_sup`), never by hand.
  G-EVAL, G-CKPT and G-SUITE are re-run on tree_bs (`kit12/records/geval_bs.json`, `gckpt_bs.json`, `gsuite_bs.json`): 0 regressions
  against tree_l2b, the 11 new tests passing.
* R7 the GPU smoke on the REAL B-s argv carries `along_head_probe` pass AND the `along_sup` probe on a real bank batch:
  `along_sup` finite and > 0 at W 1.0, `along_sup_n` > 0, a non-zero gradient on `along_head.2.weight` from the term alone, and an
  all-false mask reading exactly 0.0 (the zero control that proves the probe works).
* R8 the bank's own speed: bank `kin3[:,0]` equals the speed of the same record's own arc to float tolerance on both banks
  (`kit12/records/bank_kin3_arc_s0|s1.json`, MEASURED 1.4e-14 m on 2.46M / 2.50M records before this prereg).

## Arms (argv of record fixed from source)
`BS_sK` (K = 0, 1) = `T9_sK`'s argv of record (`C:/Users/Admin/lever3/runs/T9_sK/argv.json`) with exactly these changes: `--out` ->
`C:/Users/Admin/lever3/runs/BS_sK/train`, and `--along-head on --w-along-sup 1.0 --along-sup-windows swap` appended. So: init UE_sK,
3,000 steps, lr 1e-4, warmup 100, dagger p 0.5 with label speed_v1 on T6's deep bank (ticks 1, 2, 3), w_acc 49.6969, the same seed,
union and data. Tree `tree_bs`. Rendered and verified by `kit12/bs_argv.py`; W and K come from `kit12/records/PI_GO_BS.json`.
Control: `T9_sK`. BS - T9 isolates the head plus its supervised loss at T9's dose and label.

## Control side: T9r, reused from the B-hd read (not re-rolled)
The B-hd read re-rolled T9 today through `read_tree_l2b` (T9r) and its C1 reproduced the dose read's per-seed D_T9 exactly
(`next_recov/bhd/C1_T9R.json`, difference 0.0). Those files are the control here, unchanged:
`next_recov/bhd/out/t1/I10T9r_*` (aged P30 `RR50E1P30` and fresh `RR50E1`, both seeds) and `next_recov/bhd/replay/REC_T9r_s{0,1}.npz`,
616 files, frozen before this prereg in `next_recov/bs/T9R_CONTROL_MANIFEST.json`, T9r block sha256
`8d1ea6586afa851e03346186454d784c193bc97f32b8426de50d8b479022ac31`. The BS arms are rolled by the same tree (`read_tree_l2b`; the
model file is unchanged, so a BS checkpoint builds B-hd's model) with the same rollout argv, only checkpoint, tag and output paths
changed.

## Primary
`D_S = mean_w (along_excess_w(BS) - along_excess_w(T9r))`, aged P30, readout K, own-pose cells, the along excess exactly as the
B-hd read computes it (`next_recov/bhd/bhd_read.py`), paired by (seed, window), seeds pooled, episode-cluster bootstrap over the
141 episodes, B 2000, rng 0, 95 % percentile. Floor F = 0.248 m (T6 training-seed spread, H-ST-STATEPART-2). Tier T1-kin/hb0.2.
The interval answers the episode question; F stands in for the training-seed question.

| name | condition |
|---|---|
| S-LOWERS | upper CI < -1.0 m, AND D_S < -F, AND both per-seed D below 0 |
| S-NO-EFFECT | the whole CI inside (-1.0, +1.0) m |
| S-RAISES | lower CI > +1.0 m |
| UNRESOLVED | otherwise |
| BLOCKED | a control fails |

## Secondary (registered; names the head's state and, with the primary, the next arm)
`dvhat_replay.py` (`next_recov/l2b/diag/`, unchanged, sha256 d4e3b819...) on each BS arm's aged primary argv, the first 20 grid
clips (`--max-windows 20`), every model call. `r_K = median |dv_hat| / median |dv|`, dv the speed offset at the final pre-roll
re-base (own minus logged, m/s) over all windows of the arm's own replay record `REC_BS_sK.npz` (as `gap_stats.py`).
| head name | condition |
|---|---|
| HEAD-SPEAKS | r >= 0.25 on both seeds |
| HEAD-SILENT | r < 0.05 on both seeds |
| HEAD-PARTIAL | otherwise |
For reference, B-hd reads r 0.0187 / 0.0213 and L2B 0.0143 / 0.0101 under this rule.

## Controls (any failure makes the primary name BLOCKED)
* C1 control identity: `next_recov/bs/t9r_manifest.py check` reads the T9r block sha256 above (EQUAL); and D_T9r against T6's
  banked dumps, computed by the B-s read's own code path, equals `C1_T9R.json`'s per-seed values (-0.5472 / -0.5363 against the dose
  read, D_T9r -0.5418) to 4 decimals.
* C2 each BS arm's GPU-smoke selfcheck carries `along_head_probe` pass and the `along_sup` probe pass on the real argv (R7).
* C3 after training, for each BS arm: `along_head.2.weight` is non-zero, every `along_head.*` parameter has optimiser state, the
  checkpoint loads strictly into `read_tree_l2b`; `along_sup` is finite in every log line with `along_sup_n` > 0; the run's
  `levers.along_sup` equals the argv (W 1.0, K swap).
* C4 the BS rollouts' window keys equal T9r's (and T6's).
* C5 each BS rollout argv equals T9r's except checkpoint, tag and output paths (`ARGV_DIFF.json`).
* P0 this file carries its frozen sha256; a mismatch is BLOCKED.

## Blind reads (conditional)
Run only when the primary reads S-LOWERS; they set the wording of a lowering and nothing else. Definitions as PREREG_L2_BHD:
camera-frozen (`--scene frozen`) and band-off (`--limit off`), both arms (BS and T9r) re-rolled aged P30 under each mode, `D^X`
paired, `S_X = 1 - D^X / D_S`, the same wording rules (camera-carried only if S_cam lower CI > 0.5; "needs the band channel" if
S_band lower CI > 0.5; the card always states the head was trained with the logged band and route as inputs). Under any other name
they are not run, and the report says so.

## Beside (reported with every name, never decisive)
The four families BS - T9r, aged and fresh, STRATEGIC in full; the fresh guard (every fresh four-family cell where BS is separated
worse than T9r, with value and interval); beta on dv * t_k for BS, T9r, BHD and L2B; BS - T6 and BS - BHD on the along excess
(BHD's files frozen in the same manifest, BHD block); T9r's own seed spread; the sign of mean dv_hat against the sign of -mean dv
per seed; the training-side trunk cost: BS against BHD on the logged `ade`, `lon` and `total` over the last 50 log lines, and
`along_sup` at the last step.

## Meaning (committed)
| primary | head | next |
|---|---|---|
| S-LOWERS | SPEAKS or PARTIAL | the lever is found: wording per the blind reads, the fresh guard; then a third seed and the head-only (`h.detach`) attribution arm (each needs a PI go) |
| S-LOWERS | HEAD-SILENT | the excess fell but the head stayed quiet, so the trunk change carries it: next the head-only arm to attribute (PI go) |
| S-NO-EFFECT | HEAD-SPEAKS | the head says the gap but a linear speed offset does not lower the excess (the plan cancels the shift, or its shape is wrong): next a per-knot head or B-s on all windows (PI card) |
| S-NO-EFFECT | SILENT or PARTIAL | the supervised term at W 1.0 does not make the head speak from O's read: next B-s on all windows (option 2) or a larger W (PI card) |
| S-RAISES | any | report it with the fresh guard; next a smaller W (PI card) |
| UNRESOLVED | any | a third seed for both arms (needs a PI go) |
| BLOCKED | - | fix the failed control and re-read; no new training |

## Stated guess (HYPOTHESIS, written now)
HEAD-PARTIAL (r between 0.05 and 0.25 on at least one seed: O's read does not carry the logged speed well); D_S between -0.3 and
+0.1 m, so S-NO-EFFECT is the most likely name.

## Cost (ESTIMATED from T9 and BHD: about 1,200-1,320 s per 3,000-step arm)
Dev-box GPU about 0.7 h for 2 smokes and 2 arms under the shared lock. CPU: 4 BS rollouts + 2 replays, 2 dv_hat replays and the
read, about 3-4 h under the memory gate (T9r reused); the 8 blind rollouts + 8 replays only after an S-LOWERS.

## Changes from PREREG_L2_BHD (all before any data)
1. A new loss term on the head (`--w-along-sup 1.0 --along-sup-windows swap`), on tree_bs (one trainer file changed, model file
   unchanged); the term also trains O's trunk (design choice above).
2. The control side is reused from the B-hd read (T9r), frozen by a sha256 manifest; C1 becomes control identity plus the 4-decimal
   reproduction of D_T9r.
3. R7 / C2 extended by the `along_sup` probe; C3 extended by the `along_sup` log and lever checks; R8 added.
4. BS - BHD and the trunk-cost comparison added beside; the meaning table rewritten for the S names.
