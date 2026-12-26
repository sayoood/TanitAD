# PREREG_V8F_PROOF_ADD154 — HEADCONST10K: does row 218's gain come from the scene, or would a constant closing input of the same mean give it?

Frozen before any tool or run of this card, before any rollout with a constant closing, and before the logs from which the constant is computed are pulled. Tier **T1-kin/hb0.2** (kinematic rollout on the model's own actions; logged camera frames; the lead does not react). Never driving performance. The control of card ADD152 (PI, 2026-11-28, verbatim: "Card, build and run it"), asked for by the coordinating session before the specification adopts row 218's consequence.

## 1. Why this card

Row 218 (card ADD152): fed as the closing input of the every-step reader-form rule, the row-217 heads' closing (mean of the two seeds) lowers U on eval-141 (`HEADCLOSE10K-U-LOWER`, -0.0125 [-0.0241, -0.0033]) and contact at age (P30 C -0.0164 [-0.0345, -0.0043]), with F at age +0.0297. The specification's standing condition (CANDIDATE_SPEC_V8F_10K_2026-11-20.md, the closing-form condition) adopts no closing form while its gain is not shown to come from the scene; row 145 found a constant -1 m/s matching an earlier estimate's gain. The head's closing is biased low: on the 12,968 eval-141 frames it covers its mean is -2.395 m/s (sd 3.40, median -1.97), and on the 3,430 label frames the head mean is -0.477 against a label mean of +0.186 (coordinating session, from `visuals/head_label_table.csv`, built from `rulefc/hc/table/HEAD_TABLE.npz`). A negative closing makes the rule more conservative, which alone could lower U and raise F. This card holds the mean fixed and removes the scene.

Stated guess before data: `HEADCONST10K-CONSTANT-EXPLAINS` (the bias is large against the head's scene-driven spread on the looks that matter), with F lower for the head than for the constant.

## 2. The constant and its table

* **The constant K** (rule fixed here, computed once, before any constant rollout): the mean of the fed closing input `c_src` over every look of the main phase with `present` True and `est_ok` True (the tick logs `rule_log_<run>.npz` and the later-look logs `rule_log_mid_<run>.npz`) of the six ADD152 runs `H_RQ50KV1_s0..s2` and `H_RQ50KV1_P30_s0..s2`, pooled with equal weight per look, rounded to 0.001 m/s. If those logs cannot be read whole (a run missing, a key missing, fewer than 10,000 looks), K = -2.000 m/s. The value of K and its source counts are written to `rulefc/hk/CONST.json` and TIMES_NOTE before any constant rollout.
* **The table** `CONST_TABLE.npz`: the rows of `HEAD_TABLE.npz` (4b4a7856ceaa79c8), `est` = K exactly where the head table is finite (frames 9 and later) and NaN where it is not (frames 0 to 8), so the rule takes closing 0 on exactly the looks where V1 took 0. The table carries no frame-to-frame or clip-to-clip variation: the scene is removed, the mean and the support are kept.

## 3. Runs (box 2, after the LEADACC job releases the busy marker; RH_s0..s2, readout K, reader seeds 0, 1, 0, heading bound 0.2, rule every 1, form RRe of the unchanged wrapper rzgfhqet 02a58e65)

| run | grid | pre-roll | closing table |
|---|---|---|---|
| `H_RQ50KK_s0..s2` | grid141, 2,399 windows | none | CONST_TABLE |
| `H_RQ50KK_P30_s0..s2` | grid_p30, 1,271 windows | 30 steps | CONST_TABLE |

Argv of each run equals that of `H_RQ50KV1_s<m>` / `H_RQ50KV1_P30_s<m>` (card ADD152) apart from the table path and the names. Order m = 0, 1, 2, grid141 then P30.

## 4. Controls (all must pass before any value is opened; a failed control stops the card, a successor is frozen)

* **k1 constant**: K recomputed on the dev box from the pulled logs equals `CONST.json`; the table has the head table's rows, `est` == K on every finite head row and NaN on every other row; the table sha256 equals the queue's pin.
* **k2 runs**: done files, 141 dump files with finite plans, rule and later-look logs (q = 1 .. 9), argv equal to the queue row and to the V1 partner's argv apart from the table path and the names, the run line with the constant table's sha256; the V1 and E1 partner dump files equal the box-2 sha lists.
* **k3 fed values**: as t5 of card ADD152 against CONST_TABLE (and the V1 runs against HEAD_TABLE): the fed closing equals the table at the look's clip and frame on every row with a value; v_L = max(0, v + closing) on every present look.
* the landed readers' controls, and the age engines of card ADD147 (as card ADD152).

## 5. Reads and names (paired episode-cluster bootstrap pooled over the three model seeds; it answers another draw of episodes; bar: spread of `H_RQ50KE1` (grid141) and of the age partner (P30) over the seeds)

* **VK** (primary): `H_RQ50KV1 - H_RQ50KK` on grid141; **VK-P30**: `H_RQ50KV1_P30 - H_RQ50KK_P30`. Headway U, C, F and the four families with their intervals.
* **Name** (from VK and VK-P30 together): `HEADCONST10K-SCENE-CARRIED` if VK U is LOWER, or VK-P30 C is LOWER with VK-P30 U not HIGHER (the two gains row 218 reported); `HEADCONST10K-CONSTANT-BETTER` if, in a pair, U or C is HIGHER (the constant does better) and neither SCENE-CARRIED clause holds; `HEADCONST10K-CONSTANT-EXPLAINS` otherwise. F of both pairs is reported beside each name.
* **Beside** (names nothing): `H_RQ50KK - H_RQ50KE1` on grid141 (does a constant alone lower U against closing zero).
* **Consequence committed**:
  * SCENE-CARRIED: the closing-form condition holds for the head's closing; the coordinating session adopts row 218's consequence (specification section 1, the rule line).
  * CONSTANT-EXPLAINS: row 218's gain is not shown to come from the scene; the specification does not adopt the head's closing; the next lever is the head with its bias removed (the head closing minus its own mean offset on the fit clips' labelled frames, a fixed shift learned offline from labels), its own card.
  * CONSTANT-BETTER: neither the head's closing nor the constant is adopted by this card; to the PI with the measured cost (a constant closing is a margin, not a read of the lead).

## 6. Cost (stated before running)

Box 2: 6 rollouts, about 8 min each as in card ADD152, about 50 min, after the LEADACC job (a waiter polls the busy marker by script; no model turns). Disk on box 2: about 171 MB of run folders against 1.75 GB free and the queue's 1.5 GB floor (the queue stops itself below it). Dev box: a pull of the twelve rule logs (small), the reads (CPU). No training, no encode, no pod.
