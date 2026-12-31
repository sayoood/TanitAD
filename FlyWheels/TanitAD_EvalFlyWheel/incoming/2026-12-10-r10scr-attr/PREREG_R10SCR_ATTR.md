# PREREG_R10SCR_ATTR (DRAFT, written before any attribution-read data; the MM seals it)

Status: **SEALED by the MM, 2026-12-10, before any attribution-read data exists** (no attribution roll has run; the pod has not been touched for it). The sha256 of this file as landed is recorded in GOALS_AND_CLAIMS `D-R10SCR-ATTR-PREREG-1`. The two outcomes and the threshold were set by the MM and are unchanged from the draft; section 8 records the MM's rulings on the build agent's questions and adds one control (`switch_reached_the_roll`). The read itself still needs the PI's go (about 1.8 pod GPU-h).

Evidence classes: the heads read numbers are MEASURED (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-10-r10scr-read/`, `R10_R10SCR_VERDICT.json`). Everything about the attribution read is
HYPOTHESIS until it is read. Tier of every number the read will produce: **T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, backend B_POD** (RTX A5000 roll, pod CPU scorer; never closed loop).

## 1. Question

R10-SCR (`nt-r10scr-s0`, joint online per-term PDM scorer, card `2026-12-04-r10scr-build/PREREG_R10SCR.md`) read ADVERSE on navtest at step 21,837 (heads read): PDMS 81.89 / 81.86 (seeds 0 / 1)
against A1X-C 84.10 / 84.03, paired delta **-2.204 / -2.162 (mean -2.183)**, EP -7.6 points, NC and TTC better, its selected 4 s plans 2.71 m shorter (17.40 vs 20.12 m).

Where does the loss sit?
* **SELECTOR.** In `model.eval()` the rank key is the heads' `log(NC*DAC*(5 TTC+5 EP+2 C)/12)` (`refcv10_scorer.selection_override`, called at `refc_v3.py:2763`); training uses `blended`, A1X-C's key.
* **DECODER.** The scorer's BCE reaches the decoder (q is not detached), so the candidate fan itself may have moved toward slower candidates.

## 2. Design (no training)

Read the SAME checkpoint (`nt-r10scr-s0/ckpt_ema_21837.pt`, A1X-C's sealed read step, ruling D1/D2) with **A1X-C's rank key (`blended`) at eval**, everything else identical to the heads read.

* The switch: `stack/tanitad/refs/refcv10_scorer.py`, env var `TANITAD_R10_EVAL_RANK` (`heads` = today's behaviour and the DEFAULT; `blended` = `selection_override` returns `blended` unchanged in eval
  while `r10_sel_score` is still exported; any other value raises). Training is bit-identical in every state (test `stack/tests/test_r10_scorer_eval_rank_switch.py`: default == heads; `blended` equals A1X-C's
  argmax on a batch where the two keys disagree; training forward identical in all three env states; a bad value raises; the module with the `blended` branch deleted FAILS the `blended` check).
* The tree: the arm tree at its launch commit (`tree_r10_r10scr_3ef9b2a93ecb`, commit `3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e`) plus **exactly one patched file**, `stack/tanitad/refs/refcv10_scorer.py`
  (git blob `426dfd7e45e2fd8bb57e4266281d47256997920c`, sha256 `404c34570fa21e0446b5aa0151bb463498da56cffa348262a25bcf7983f47a2d`; the launch commit's file is blob `7a257e8a`), installed as the separate tree
  `tree_r10_r10scr_3ef9b2a93ecb_attr` by `pod/r10_attr_tree_install.sh` (every other file byte-equal to the arm tree by sha256 list; the patched file equal to the deliverable).
* The read: the R10-SCR arm read with exactly two differences: tag `ra` (run dir `/workspace/r8ns/nt/r10read/r10scr_attr/`) and `TANITAD_R10_EVAL_RANK=blended`. Both inference seeds (`R8_LEGAL`, `R8_LEGAL_s1`),
  the same 12,146 navtest tokens, the arm read's own `config.json`, per-arm battery dir (D8(e)), md5 list and run record. One read; no second read.

## 3. Quantity

**R = mean over the two inference seeds of (PDMS_attr - PDMS_heads), x100, paired on the 12,146 tokens.** `attr` = this read; `heads` = the banked R10-SCR read
(`2026-12-10-r10scr-read/scores/r8nt_rs_R8_LEGAL{,_s1}.csv`). The heads read's delta vs A1X-C is **-2.183**.
Estimator: A1's pinned paired log-cluster bootstrap (B 2000, seed 0, cluster `log_name`, sensitivity `nuplan_drive`), the same `r10_read._pair` as the arm read; it answers *another draw of LOGS* only.

## 4. Outcomes (both committed in advance, MM-set)

| outcome | rule | named next arm |
|---|---|---|
| **SELECTOR-DOMINANT** | R >= **+1.09** (recovers at least half of the -2.183 loss) AND the paired attr-minus-heads delta is separated above 0 (CI-lo > 0) at BOTH `log_name` and `nuplan_drive` level at BOTH seeds | fix the selector with ZERO training first (an EP calibration of the rank key, pre-registered before it is run), then a selector-only training change |
| **DECODER-DOMINANT** | R < +1.09, OR not separated above 0 (anywhere) | R10-SCR with **q DETACHED** (the scorer as a pure critic; its BCE no longer reaches the decoder), a training arm |

The rows are exhaustive and mutually exclusive (`code/r10_attr_rules.py::attr_outcome`; each clause has a RED test). A drive level that cannot rule counts as NOT separated.
Reported BESIDE the verdict, deciding nothing: the EP delta (attr minus heads, attr minus A1X-C), the selected-plan length delta (`code/diag_progress_attr.py` on the three seam files), the four metric families
(attr vs A1X-C, per seed; STRATEGIC and distance keeping are UNAVAILABLE on the NAVSIM bridge, carried with their reason and n), CAP slices (attr vs heads and attr vs A1X-C), the attr-vs-A1X-C reading
under the R10-SCR card's own outcome table (decides nothing here), the recovered fraction R / 2.183, and the inter-seed spread of the two deltas.

## 5. Controls (must pass or NO verdict is quotable; a control not supplied is a failure)

K6 self-pair reads exactly 0 [0, 0] (attr vs A1X-C pairing and attr vs heads pairing); the shuffled (wrong-token) pairing widens the interval (both pairings); K0-POD backend identity record; the heads read in hand
equals its banked verdict (delta vs A1X-C per seed within 5e-4, mean -2.183 within 2e-3); the three-way identity delta(attr-A1X-C) = delta(heads-A1X-C) + delta(attr-heads) within 1e-3; scorer count guards on all
three score sets; **EQ-A1XC on the patched tree** (A1X-C's `ckpt_ema_21837.pt`, A1's bridge config, rolled under the `_attr` tree on SMOKE20, must reproduce A1X-C's banked plans to **1e-4 m** at both seeds; A1X-C has no
heads, so the override is the identity and any movement is code drift; the record names `3ef9b2a9..._attr_426dfd7e`); **the eval-rank reach check** (refusal `ZZREFUSE_eval_rank_not_blended`: on the BUILT model, in
eval, the chosen index equals argmax(`blended`) on every row of a seeded batch of the model's fan size where the two keys disagree on >= 1 row, `r10_sel_score` still exported, the loader's stamp says `blended`).

**Added at sealing (MM ruling A4): `switch_reached_the_roll`.** The attr read and the heads read roll the SAME checkpoint at the SAME inference seed, and EQ-A1XC shows the roll reproduces to 1e-4 m. So if the env switch never reached the roll, the two seams are equal on every token. The control passes only if, at EACH inference seed, the selected plans differ (max |pose difference| > 1e-3) on at least 1 % of the 12,146 tokens (`code/diag_progress_attr.py` `reach_roll`, `code/r10_attr_read.py::control_roll`; both seeds' diag files are required, a missing one FAILS; tests `tests/test_attr_reach_roll.py` and `test_RED_without_the_post_roll_diag_the_verdict_is_withheld`). This is the end-to-end reach proof on the roll's own output, beside the synthetic-batch reach check.

## 6. What this read cannot say (stated before the data)

* It reads ONE checkpoint at ONE training seed. The paired bootstrap answers *another draw of LOGS*; it is blind to training variance (H-ESTIM-SEED-1) and the second variance, *another inference run*, is only
  visible as the spread between the two seeds' deltas (reported beside). R is read against F_inf (A1X-C's two reads differ by 0.0709) and that spread; R >= 1.09 is ~15x F_inf.
* SELECTOR-DOMINANT does not say the decoder is innocent: R in [1.09, 2.183) leaves a residual the selector did not recover. The recovered fraction is reported; the card's two rows are not widened.
* DECODER-DOMINANT with 0 < R < 1.09 and a separated recovery is a MIXED result by the numbers and is reported as such beside the row; the committed row still reads DECODER-DOMINANT (the MM's text).
* The reach check runs the real loaded selector and its real caller on a synthetic seeded batch, not a forward of the model on real frames (that needs the NavSim inputs and the GPU). The full-model forward is
  covered on the CPU rig by the stack test. The roll's own plans are the evidence that the key reached the roll: EQ-A1XC plus the attr-vs-heads plan-length diagnostic.
* It does not test the card's named ADVERSE next arm (EP down-weighting); the MM's order is attribution first.

## 7. Provenance and blobs (MEASURED, filled by the MM at sealing)

Kit: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-10-r10scr-attr/` (HANDOFF.md has the manifest with blobs). Arm-read kit it reuses unchanged: `2026-12-07-r10-arm-read/` (rulings D1-D8(e)).
Open decisions for the MM before sealing: see HANDOFF.md "MM questions" (the go file name, whether a second read of the same checkpoint needs its own PI go text, the families for attr-vs-heads).

## 8. MM rulings at sealing (2026-12-10, pre-data)

* **A1 (go file; agent Q1).** Yes, this is an intended second read of the same checkpoint. It is NOT the arm read's "one read" (ruling D2 governs the sealed R10-SCR outcome, which stays ADVERSE whatever this read says). It gets its own go file `AMENDMENT_ACK_R10READ_R10SCR_ATTR.txt`, written by the MM only with the PI's own go words for THIS read (REFCV10_PLAN R1, ruling D5's rule).
* **A2 (threshold; Q2).** 1.09 stands as written. No MIXED row: a separated R in (0, 1.09) reads DECODER-DOMINANT, and the recovered fraction R / 2.183 is reported beside, as section 6 already says.
* **A3 (attr vs A1X-C; Q3).** Keep the R10-SCR card's outcome row for the attr read in the verdict, beside and deciding nothing. It can never re-open R10-SCR's sealed ADVERSE.
* **A4 (reach; Q4).** The synthetic-batch reach check is accepted as the PRE-roll check, and the post-roll control `switch_reached_the_roll` (section 5) is added as the end-to-end proof on the roll's own plans. It needs no new bridge field: it compares the attr and heads seams directly.
* **A5 (K0; Q5).** Reusing A1's `K0_POD.json` is correct: K0 is a backend identity (the pod's CUDA roll + CPU scorer), not a tree property. EQ-A1XC on the patched tree is what covers the tree.
* **A6 (tree id; Q6).** Confirmed: `<c40>_attr_426dfd7e`. Any change to the patch changes the id, the payload and the sha list together, and needs a re-seal.
* **Not decided by this read:** the R10-SCR claim stays ADVERSE (one training seed, H-ESTIM-SEED-1). This read only says where the loss sits, and so which arm runs next.
