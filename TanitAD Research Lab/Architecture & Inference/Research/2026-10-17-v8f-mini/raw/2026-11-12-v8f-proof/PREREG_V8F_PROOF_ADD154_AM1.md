# PREREG_V8F_PROOF_ADD154_AM1 — HEADCONST10K amendment 1: a held-out constant, row 145's constant, and the debiased head

Frozen before any rollout of card ADD154 (none has run; the waiter was stopped before it launched) and before the held-out constant is computed. Asked for by the coordinating session, agreed with the other session (2026-11-28). Card ADD154 (901b339ead7d42ca) holds except where this amendment says otherwise. Tier **T1-kin/hb0.2**; never driving performance.

## 1. What changes and why

Card ADD154's constant K = -0.956 m/s was computed from the V1 looks on eval-141, the windows it is judged on (inputs, not outcomes). The other session asks for a constant independent of those windows. The arm `H_RQ50KK` (K = -0.956) is **dropped**: the arm `H_RQ50KM1` (row 145's -1.000 m/s) is within 0.05 m/s of it. Its value and source stay recorded in `rulefc/hk/table/CONST.json`.

## 2. The held-out constant and the debiased head (rule fixed here, computed once on box 2 before any rollout)

* **Clips**: the 443 held-out corpus clips of card ADD149's split (split seed 148, `train_full_box2.py` 0433cde4: the manifest clips with lead rows, permuted with seed 148, the last 10 % after `round(0.9 n)`), the clips row 217's held-out read used.
* **Head**: the mean of the seed-148 and seed-149 heads' closing per frame, as in card ADD152 (`head_outputs`, both checkpoints' sha256 checked).
* **Frames**: the frames where both heads have a value (a full 10-frame window, frames 9 and later) **and the label closing is finite** (`token_labels`: a lead present with a run of at least 3 frames). The rule takes the closing input only on looks with a lead present (row 218, t5: present looks), so a mean over frames without a lead would weight frames the rule never reads. Labels are used offline only, which the label rule admits. These are the n_S frames of row 217's held-out read (11,623); the control checks that count.
* **K_HO** = the mean of the head-mean closing over those frames, equal weight per frame, rounded to 0.001 m/s. **L_HO** = the mean label closing over the same frames. **Bias B = K_HO - L_HO.** Beside, not used: the head-mean over all frames 9 and later of the 443 clips.
* **Tables** (all on the head table's rows and support, NaN at frames 0 to 8, so closing 0 on exactly the looks where V1 took 0):
  * `KHO_TABLE.npz`: est = K_HO;
  * `KM1_TABLE.npz`: est = -1.000;
  * `HB_TABLE.npz`: est = (head-mean closing) - B (the scene variation kept, the offset to the labels removed).
* K_HO, L_HO, B and the counts are written to `rulefc/hk/heldout/HELDOUT.json` and TIMES_NOTE before any rollout.

## 3. Runs (replaces card section 3; box 2 after LEADACC; RH_s0..s2, readout K, reader seeds 0, 1, 0, heading bound 0.2, rule every 1, form RRe of rzgfhqet 02a58e65)

| arm | table | grids |
|---|---|---|
| `H_RQ50KKH` | KHO_TABLE | grid141 and `_P30` (pre-roll 30) |
| `H_RQ50KM1` | KM1_TABLE | grid141 and `_P30` |
| `H_RQ50KHB` | HB_TABLE | grid141 and `_P30` |

18 runs. Argv of each equals its V1 partner's (card ADD152) apart from the table path and the names. **Disk on box 2** (1.75 GB free, queue floor 1.5 GB; about 0.51 GB for 18 runs): the queue runs in three chunks of six (one model seed each); after each chunk its run folders are pulled to the dev box, every file is verified by sha256 against box 2, and the box-2 copies are deleted (re-creatable: the rig is deterministic, row 218's t2 and t3). The floor rule of the queue is unchanged.

## 4. Controls (card section 4, with):

* **k1** (replaces the eval-look constant check): the held-out job's checks pass (both checkpoints' sha256; 443 held-out clips, disjoint from the fit clips and the eval clips; the frame count of section 2 equals 11,623; each head's held-out closing r reproduces row 217's, 0.393 and 0.422 as in `box2_all{,149}/FULL.json`, within 0.002); every table equals its rebuild from HEAD_TABLE and HELDOUT.json; the tables' sha256 equal the queue's pins.
* **k3 fed values** for every arm against its own table.

## 5. Reads and names (replaces card section 5 where it differs)

* **Primary**: VK = `H_RQ50KV1 - H_RQ50KKH` on grid141 and VK-P30 = `H_RQ50KV1_P30 - H_RQ50KKH_P30`. The name rule of card section 5 is unchanged (`HEADCONST10K-SCENE-CARRIED` / `-CONSTANT-BETTER` / `-CONSTANT-EXPLAINS`), and so are the consequences.
* **Beside, each with its own word and no consequence of its own**:
  * VM = `H_RQ50KV1 - H_RQ50KM1` (and P30): the same name rule, reported as `HEADCONST10K-M1-<word>`;
  * HE = `H_RQ50KHB - H_RQ50KE1` (and P30 against `H_RQ50KE1_P30`), row 211's zero closing: does the head carry anything beyond its bias? Word `HEADCONST10K-HB-U-<LOWER|HIGHER|NOT-SEPARATED>` with C and F;
  * HV = `H_RQ50KHB - H_RQ50KV1` (and P30): the debiased head against the biased one.
* All four families, tier, estimator and intervals in every pair. HE and HV go to the coordinating session with row 220 for its decision on the closing form.

## 6. Cost

Box 2: the held-out job (443 clips x 2 heads, T0; about 3 min, row 217's read loaded them in about 2 min); 18 rollouts, about 8 min each, about 2.4 h, in three chunks with a pull and a sha256 check between them. Below the 12 h line. Dev box: the reads (CPU).
