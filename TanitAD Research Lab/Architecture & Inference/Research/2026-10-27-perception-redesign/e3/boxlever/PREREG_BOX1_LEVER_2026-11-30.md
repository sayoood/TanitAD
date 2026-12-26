# PRE-REGISTRATION: the committed next lever if E3 fails BOX-1 (trained de-duplication)

**MM 4a3d05, 2026-11-30 ~00:00Z.** Written BEFORE E3's final read (no E3 HOLD number exists). Register row: `H-R9-BOX1-LEVER-1` in `Project Steering/GOALS_AND_CLAIMS.md`.

## 1. Why

* **BOX-1** (`REFCV9_DESIGN.md` §5.2) is AP@2 m on the RAW head output, with NO post-hoc NMS, **≥ 0.45**, AND separated above refcv8. Its note reads: *"it must reach the zero-training NMS floor by training"*.
* §5.4 commits a next lever for "BOX-1 PASS, BOX-2 FAIL" and for "BOX-3 FAIL", but **none for BOX-1 FAIL**. This document is that missing row.
* The risk is real. E3's in-run EMA `box3d_ap2m` (T0, TRAINER eval, not quotable as a result) is flat: 0.313 at step 500, 0.318 at step 31,000. The D1 early read (DEV, T0) gave 0.354. E3's argv carries no de-duplication lever.

## 2. What is already MEASURED (E1 box family; register row `H-R9-E1-B3`, verdict files `e1/verdicts/B3/`)

* **The NMS floor.** Training-free, score-free post-hoc NMS (refcv8 train radius 2.5 m) lifts C0 from **0.330 to 0.469** AP@2 m. Duplicates fall from **2.07 to 1.04** boxes per object.
  ⇒ The head already ranks well enough to clear the bar once duplicates are removed. The deficit is DUPLICATES.
* **B3 = `--r9-box-quality` + `--r9-box-dn` + `--r9-box-class-sqrt`** (argv `stack/ops/runs.d/r9e1_B3.argv.json`).
  * ⚠️ It is NOT an in-loss NMS. The in-loss NMS is B3p (`--r9-box-inloss-nms`), which never ran. *(This corrects the MM's LOOP_STATE note of 2026-11-29 23:25Z.)*
  * B3's result: duplicates 2.076 → 1.560 per object (separated), and **AP@2 m −0.0525 [−0.0587, −0.0456]**, a veto.
  * Its mechanism, MEASURED: the SCORE SCALE moved. At the fixed gate, precision rose +0.230 and recall fell −0.223, while the gate-free AP fell (ranking worse).
  * With post-hoc NMS on both arms: B3 0.4458 vs C0 0.4688 (−0.0230, separated worse).
* **The head as trained, at 9b71d987** (code map, file:line in the MM's notes):
  * Hungarian one-to-one matching, re-matched at each of 3 decoder layers (deep supervision).
  * A sigmoid-focal presence loss with a HARD target of 1 on the match and 0 on every other slot, duplicates included.
  * 300 `learned_ref` queries, each with a fixed (x, y) anchor; centre = anchor + tanh(·) × 4 m.
  * No DN groups and no quality target are on in E3.

## 3. Hypothesis and what B3 could not separate

* **H.** Duplicates arise because neighbouring anchored queries see near-identical inputs, and three self-attention rounds are too few to tell them apart. Either of two levers addresses that:
  * contrastive DN negatives, displaced 2–4 m, which train the head to reject near-duplicates;
  * a deeper decoder, which gives more query-to-query rounds.
* **What B3 left open.** B3 bundled three changes, and the AP loss is consistent with the QUALITY TARGET re-scaling the score. Nothing attributes it to DN.
  * The arms below decompose that bundle. The quality-only arm is the attribution control.

## 4. The experiment (the E1 box rig, exactly as B3 ran it)

* **Rig.** E1's flat box arm, warm start `ckpt_ema_48852` (refcv8 final EMA), 4,000 steps, lr 1e-4. The read uses B3's verdict instrument (`r9_e1_verdict.py` box clauses) vs **C0**, against the **C0/C1 training-replicate floor** (§4.3, H-ESTIM-SEED-1).
* **Arms** (each one flag set away from C0; launch-gated like every E1 arm):

| arm | flags | role |
|---|---|---|
| **BX-DN** | `--r9-box-dn` | the primary candidate |
| **BX-L6** | `--r9-box-layers 6` | depth |
| **BX-DNL6** | both | the combination, read only if both singles pass clause 1 |
| **BX-Q** | `--r9-box-quality` | attribution control: B3's AP loss is predicted to reproduce here and NOT in BX-DN |

* **Bars, per arm, vs C0, paired, beyond 2 × the C0/C1 floor.**
  * **(1)** boxes per object at the fixed P=R gate (no NMS) separated LOWER.
  * **(2)** AP@2 m all (no NMS) separated HIGHER by **≥ +0.07**, half of the 0.330 → 0.469 NMS gap.
  * **(3) VETO:** no AP metric (all / 0-20 / 20-40 / 40-60 / 20-60 m, AP@1 m) separated worse.
  * **(4)** TP class accuracy not separated worse.
  * Reported beside, not bars: post-hoc-NMS AP@2 m on both arms, and the precision/recall split at the fixed gate.
* **Committed outcomes:**
  * **PASS (some arm clears 1–4).**
    * The smallest passing change enters the refcv9 recipe for a branch from E3's final checkpoint. The schedule mirrors D1: decayed, read on BOX-1 with the sealed instrument on HOLD.
    * ⛔ That branch is new compute and needs a PI go.
  * **BX-Q reproduces B3's veto and BX-DN does not.** The attribution is MEASURED: the quality target is the score-scale defect. That holds whatever BX-DN's own result is.
  * **FAIL (no arm passes).** Next is a one-to-many auxiliary assignment (a Group-DETR / H-DETR style extra one-to-many head, discarded at inference). That is a code item: it is pre-registered then, not built now.

## 4a. AMENDMENT, BEFORE ANY BX DATA (MM 4a3d05, 2026-11-30 ~01:45Z): BX-L6 and BX-DNL6 start as an exact identity

* **Found while wiring the arms** (hand-back of `hold_r9_bx_arms`, verified from source at a4c567ef).
  * `Box3DSlotDecoder.extend_depth` appends deep copies of layer 0's FRESH build-time init (`stack/tanitad/models/box3d_head.py:328-341`).
  * The warm start loads layers 0-2 from refcv8 and leaves layers 3-5 at that init, because they are named exempt in `refcv9_perc_rig.box_c5_exemptions`.
  * ⇒ As built, BX-L6 would stack three RANDOM layers on three trained ones. Its 4,000 steps would then measure *"can three random layers be trained this fast"*, not *"does depth de-duplicate"*. A FAIL would be uninterpretable.
* **The decoder makes an exact identity possible.** Its layers are pre-norm (`nn.TransformerDecoderLayer(..., norm_first=True)`), and one final norm + head reads every layer (`stack/tanitad/models/agent_slots.py:642-708`).
  * Zeroing a new layer's `self_attn.out_proj`, `multihead_attn.out_proj` and `linear2` (weights and biases) makes it the identity on the query stream: x + 0 + 0 + 0.
* **Committed.**
  * BX-L6 and BX-DNL6 run ONLY with the appended layers initialised that way.
  * Then step 0 of BX-L6 equals C0's forward exactly, and its deep-supervision terms at layers 3-5 equal layer 2's.
  * ⛔ A fresh-init depth arm is not admissible as this experiment.
  * The build lands before either arm may be launch-gated. The provenance stamp records the init.
* **Disclosed confound, inherent to depth:** six deep-supervision terms instead of three put more weight on the shared head. It is reported beside, not corrected.
* The bars, arms and outcomes in §4 are unchanged.

## 5. Compute and when

* **Cost.** About 6 Thor-hours per arm (ESTIMATED from B3: 4,000 steps at 500–1,000 steps per hour), so about 18–24 h for the three single arms. This is after E3's final read; Thor is the only rig that has run this box rig.
* ⛔ **This is NOT launched and is not authorised.** It triggers only on an E3 BOX-1 FAIL, and then needs the PI's go for the Thor time.
* What can happen before that, at 0 GPU:
  * the argv entries and verdict entries for BX-DN / BX-L6 / BX-DNL6 / BX-Q (`r9_e1_make_argv.py` BOX_ARMS; `r9_e1_verdict.py`);
  * a check that `--r9-box-layers 6` and `--r9-box-dn` pass the launch gate's G-DVB / G-LIVE on the box rig.

## 6. Evidence class

* Every E1 number above is MEASURED on the E1 rig: T0 label level, DEV, one training run per arm, read against the C0/C1 floor.
* E3's in-run 0.313 / 0.318 are TRAINER-log numbers, used only as a risk signal, never as a result.
