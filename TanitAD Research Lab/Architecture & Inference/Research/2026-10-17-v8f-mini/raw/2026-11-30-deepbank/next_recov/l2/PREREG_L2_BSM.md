# PREREG: B-s with a supervision mask, the along head taught only on rows where O read T's own code (H-ST-BSM-1, MM, frozen 2026-12-19)

Frozen 2026-12-19T13:28:05Z, before any BSM code is built, before any smoke, training, rollout, replay or statistic. PI go 2026-12-19 ("Yes, build and run") on
`next_recov/PI_CARD_CODE_AFTER.md`, option 1. Base design: `PREREG_L2_BS.md` (sha256 da9f8c0d...) with `PREREG_L2_BS_AM1.md`
(sha256 22fa0c27...). Everything not listed under "Changes" is theirs, word for word: the along excess, the pairing, the estimator,
the floor, the bar, the tier, the blind reads and the beside reads.

## Why (MEASURED; register rows H-ST-BS-1, H-ST-BS4-1, H-ST-CODE-1 (which carries the state probe's H-PART), H-ST-RH-1..3)
* B-s at W 1.0 and at W 4.0 both read S-NO-EFFECT + HEAD-PARTIAL. More weight did not make the head say the gap.
* Code test (BLOCKED by its own control, contrast beside): with the TRUE code the head reads g 0.22 to 0.35 more than with T's own code.
  On teacher-forced rows (p_gt 0.2) O reads the label code, which carries the logged speed 2 s after NOW (`V9_SCHEMA.md:52`).
* State probe H-PART: under T's own code, h holds part of the gap (probe slope g 0.17 to 0.22) while the trained head reads g 0.03 to 0.06.
* Zero-training proxy RW (H-ST-RH-2, W-LOWERS): a ridge readout of h fitted on training rows where it drives lowers the aged part of
  the excess by -0.747 m [-1.215, -0.270] against BS, fresh part +0.027 m [-0.167, 0.227]. RC (H-ST-RH-3, H-READS): the gain comes from
  the part of the readout that follows h. RW - T9r on the aged part: -1.098 m [-1.646, -0.530], which does not clear the 1.0 m bar.
* Question: if the head's supervised term leaves out the rows where O read the label code, does the trained head read the gap that h
  holds, and does the aged along excess fall past the 1.0 m bar against T9r with the fresh drive non-inferior?

## Mechanism (a new tree `tree_bsm` = `tree_bs` + the trainer patch below; the model file unchanged)
* One new trainer flag `--along-sup-code {any, own}`, default `any`. At `any` the trainer equals tree_bs's bit for bit (test).
* At `own`, the along_sup row mask becomes `ok AND own_row`. `own_row[b]` is True iff the code O read in that loss call equals, in every
  entry, T's own code in that same call: T's own code = `model._code_pred(run_t's output)`, O's read = the `code` argument the model hands
  `run_o`. Both are captured on the LIVE model by the stage (wrappers attached after every probe, like the B-s hook); exactly one capture
  of each per loss call, or the step raises. A row with no T label reads T's own code and stays in. Under BS's argv (code_mix whole,
  o_interface full, p_gt 0.2 constant) that removes the teacher-forced rows of T, about 20 % of the swapped rows.
* Refused at launch (a lever that is declared and does nothing, or is not defined): `own` with `--w-along-sup 0`; `own` with a p_gt
  schedule constant at 0; `own` with `--o-interface cut`; `own` with `--code-mix kind`.
* S's teacher forcing (checkpoints) is unchanged and not masked: the card's question is about T's code. One lever.
* New log key `along_sup_tf`: swapped rows the mask removed in the log interval (0 at `any`). `levers.along_sup` gains `along_sup_code`.
* The plan loss and every other term are unchanged; the head's term still back-propagates into O's trunk as in B-s.

## Arms
`BSM_sK` (K = 0, 1) = `BS_sK`'s argv of record (`C:/Users/Admin/lever3/runs/BS_sK/argv.json`) with exactly two changes: `--out` ->
`C:/Users/Admin/lever3/runs/BSM_sK/train`, and `--along-sup-code own` appended. Same init UE_sK, 3,000 steps, W 1.0, swap windows,
dose 0.5, bank, seed and data. Tree `tree_bsm` (manifest recorded in `kit14/records/TREE_OK_BSM.json` before any mint).
Controls: T9r (the bar, block sha256 `8d1ea6586afa851e...`) and BS (the mask's own effect, files frozen in
`next_recov/l2/BS_BLOCK_MANIFEST.json`), both REUSED.

## Primary (against T9r, the family bar)
`D_M = mean_w (along_excess_w(BSM) - along_excess_w(T9r))`, aged P30, readout K, own-pose cells, the along excess as `bsr/bs_read.py`
computes it, paired by (seed, window), seeds pooled, episode-cluster bootstrap over the 141 episodes, B 2000, rng 0, 95 % percentile.
Floor F = 0.248 m. Tier T1-kin/hb0.2. Fresh clause: `D_MF` = the same for the fresh part (`fa`, the arm's own fresh along error), same
pairing and bootstrap; the fresh drive is NON-INFERIOR when D_MF's interval upper end is below +0.248 m.

| name | condition |
|---|---|
| M-CLEARS | upper CI < -1.0 m, AND D_M < -F, AND both per-seed D_M below 0, AND the fresh drive non-inferior |
| M-TRADES | the first three conditions of M-CLEARS hold AND the fresh drive is not non-inferior |
| M-NO-EFFECT | the whole CI inside (-1.0, +1.0) m |
| M-RAISES | lower CI > +1.0 m |
| UNRESOLVED | otherwise |
| BLOCKED | a control fails |

## Secondary 1 (against BS: the mask's own effect)
`D_MA` = mean_w (REL_along_aged_w(BSM) - REL_along_aged_w(BS)), the aged part (`ra`), same pairing and bootstrap; `D_MAF` the same for
the fresh part (`fa`).

| name | condition |
|---|---|
| MASK-HELPS | D_MA <= -F AND its interval below 0 AND both seeds' D_MA below 0 AND D_MAF's upper end below +F |
| MASK-TRADES | the D_MA part of MASK-HELPS holds AND D_MAF's upper end is not below +F |
| MASK-NONE | the whole D_MA interval inside +/- F |
| MASK-HURTS | D_MA >= +F AND its interval above 0 AND both seeds' D_MA above 0 |
| UNRESOLVED | otherwise |

## Secondary 2 (the head)
`g_head` = slope through the origin of the trained head's dv_hat against dv (logged minus own speed) on the eval aged first scored calls
under T's own code (1,271 windows), computed by the OWN condition of `codecarry/codecarry.py` and the slope of `codecarry/hprobe.py`
(the same path that read BS at 0.036 / 0.032). HEAD-READS: g_head >= 0.10 on both seeds. HEAD-FLAT: g_head < 0.06 on both seeds.
HEAD-PARTIAL otherwise. Pearson and skill reported beside.

## Controls (any failure makes the primary name BLOCKED)
* P0 this file's sha256 equals `PREREG_L2_BSM.sha256`.
* C1 control identity: T9r's block sha256 EQUAL (`next_recov/bs/t9r_manifest.py check`) and BS's block EQUAL to `BS_BLOCK_MANIFEST.json`.
* C2 each BSM arm's GPU-smoke selfcheck carries `along_head_probe`, the `along_sup` probe AND a new `along_sup_code` probe, all pass, on
  the real argv. The new probe runs a teacher-forced forward of a COPY of the built model at p_gt 0.5 and requires: every labelled row reads
  either exactly T's own code or exactly the label code; the mask is True exactly on the own rows and the unlabelled rows; at least one row of
  each kind; and the term computed with the mask equals the masked mean recomputed by hand to 1e-6.
* C3 after training, for each BSM arm: B-s's C3 (head weight non-zero, optimiser state on every `along_head.*` parameter, strict load,
  `along_sup` finite with `along_sup_n` > 0 in every log line) AND `along_sup_tf` > 0 in at least 50 of the 60 log lines AND the run's
  `levers.along_sup` equals {W 1.0, windows swap, code own}.
* C4 the BSM rollouts' window keys equal T9r's and BS's.
* C5 each BSM rollout argv equals T9r's except checkpoint, tag and output paths (`ARGV_DIFF.json`).
* C6 the launch gate: each arm trained under a PASS token minted for tree_bsm and its own argv (G-SUITE, G-DVB with an entry for the new
  flag, G-LIVE, G-EVAL, G-CKPT, G-HYG, G-CLOCK), and the kit's mutants all RED.

## Beside (reported with every name, never decisive)
PREREG_L2_BS's beside reads for BSM - T9r (four families aged and fresh, STRATEGIC in full with the reason per family where a cell is not
computed, the fresh guard listing every fresh cell separated worse, beta, sign of mean dv_hat, trunk cost); the same four families for
BSM - BS; the head fit on training rows (bs4r/headfit.py, own-code rows and teacher-forced rows apart); `along_sup_n` and `along_sup_tf` per arm;
BSM - BS4 on the excess; RW - BSM on the aged part (does training beat the zero-training readout?).

## Meaning (committed)
| primary | secondary | next |
|---|---|---|
| M-CLEARS | any | the lever is found: blind reads and the fresh guard first; then a third seed and a same-flag replicate arm (PI go) before any adoption |
| M-TRADES | any | the aged gain costs the fresh drive: no adoption; next arm BSM with `--along-sup-windows all` (own-code unswapped rows taught toward 0; no new code), PI go |
| M-NO-EFFECT or UNRESOLVED | MASK-HELPS and HEAD-READS or HEAD-PARTIAL | the mask is a real lever but short of the bar: keep it on; next, option 2 (an input that carries the gap) WITH the mask, design and prereg first (PI go on the design) |
| M-NO-EFFECT or UNRESOLVED | MASK-NONE, MASK-HURTS, or HEAD-FLAT | teacher-forced rows were not what kept the head flat: mask off; option 2 first (design first) |
| M-RAISES | any | report with the fresh guard; mask off; option 2 first |
| BLOCKED | - | fix the failed control and re-read; no new training |
MASK-TRADES or UNRESOLVED on secondary 1 is reported as written and routes like MASK-NONE for the next arm, with the numbers on the card.
A fresh-guard cell separated worse bars any proposal to adopt BSM until it is explained.

## Stated guess (HYPOTHESIS, written now)
`along_sup_n` about 20 % below BS's. g_head 0.05 to 0.15 (HEAD-PARTIAL most likely). D_MA -0.8 to -0.2 m (MASK-HELPS or UNRESOLVED).
D_M -1.2 to -0.5 m, so M-NO-EFFECT or UNRESOLVED is the most likely primary name; M-CLEARS is possible but less likely than not.

## Cost (ESTIMATED from B-s)
Build: trainer patch, tests and mutants on CPU; the full suite on tree_bsm (hours on CPU under memory gates). Dev-box GPU about 0.8 h
(2 smokes, 2 arms of about 35 min). CPU read about 3 to 4 h. Each training arm needs about 15 GiB of free commit (B-s's first attempt
died on host memory with less).

## Changes from PREREG_L2_BS
1. New flag `--along-sup-code own`, so a new tree, a new G-SUITE comparison against tree_bs, a new G-DVB entry, new mutants and a new probe.
2. Arm names BSM_sK; W stays 1.0. 3. Names M-* with a fresh clause (the lesson of H-ST-RH-1: an excess can fall because the fresh drive
gets worse). 4. Two secondaries: the mask's own effect against BS and the head's slope. 5. A new meaning table.

Evidence class of the result: MEASURED (T1-kin/hb0.2 logged frames, no T2 claim). The interval answers the EPISODE question only
(H-ESTIM-SEED-1): one training run per seed; F stands in for the training-seed question; the planner is deterministic at inference.
