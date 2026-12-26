# PREREG ADD183 (FROZEN 2026-12-10) — adapter-only warm-up on E1 tokens before the 3,000 steps

**Status: FROZEN 2026-12-10 by the coordinator, before any pod GPU step of this card.** PI go, 2026-12-10: "Both, ADD183 first" (answering "Which pod lines do you grant?": ADD183 5,400 GPU-s, ADD184 about 2,600 GPU-s). Build: `a183/tree_a183` = the pod's `tree_b2` plus `--train-only` (trainer sha256 f74212ec…, test `test_v8f_train_only.py` 91446ebf…, 10 pass; old trainer tests 207 pass, the 5 failures pre-existing on `tree_b2`), chain `a183_chain.py` b9d5dfa7… (BUDGET 5,400 GPU-s, 45 tests), tree manifest `expected_tree.json` e316c5cf…. Pod CPU dry run on real data (`/workspace/v8proof/a183/dryrun/RESULT.json`): A selfcheck PASS (4 adapter tensors, 264,448 params, zero control 0.0), B after 2 phase-1 steps only the 4 adapter tensors differ from RH_s0, C phase-2 selfcheck PASS with the K-B2 lineage clause on the real bank. Control r3 is read by the trainer's load read-back (`n_mismatch_after_load` 0 over every tensor) and the PASS record's bound init sha256; no separate dump of step-0 weights is made.

Raised by: card ADD176, name **INT-COSTS** (row 256). Its section 7 commits this lever for INT-COSTS: "adapter-only warm-up on E1 tokens before the 3,000 steps, on its own card. First diagnose which family pays."

Tier of the decision: T1-kin/hb0.2 (the model's own actions drive a kinematic rollout over logged frames; the lead does not react). Not driving performance.

## 1. What row 256 measured (MEASURED, `add176/reads/RESULT/RESULT_A176.json`)

* **The family that pays is LATERAL, and only its yaw-rate cell.** INT − CTLr yaw-rate MAE is +0.2173 deg/s [+0.0182, +0.4343], with the floor (CTLb − CTL) at −0.1631. The 15 other cells, the strategic cells included, are not separated.
* Curvature MAE +0.0048 [−0.0004, +0.0102] is beyond the floor but not separated, which points the same way: a less smooth lateral command.
* **There is no headway gain:** U +0.0027 [−0.0066, +0.0127], C −0.0008 [−0.0073, +0.0053].
* The E1 tokens differ from the frozen tokens by rel-L2 0.39 on eval-141. RH's token adapter (`V8FMini.adapter`, LayerNorm + Linear d_feat → d) was trained on frozen tokens, and the 3,000-step fine-tune moves all weights at once from that start.

**Hypothesis:** for the first steps, the shifted tokens enter through an adapter fitted to the old token statistics. The gradient that then reaches the planner heads and the world model is off-distribution and disturbs the lateral command. Fitting the adapter alone first should remove the cost. Whether it also brings the headway gain is a separate question (section 6).

## 2. The lever (ONE)

**`--train-only adapter --steps 500` as a phase before the 3,000-step recipe.**
* Phase 1: from RH_s<b>, only the parameters whose name starts with `adapter.` train. Every other parameter has `requires_grad False` and is excluded from the optimizer. The loss terms, data, bank, batch and seed are the recipe's. The learning rate is 3e-4 with 50 warm-up steps (ESTIMATED: a single Linear layer at the recipe's 1e-4 would move ~3x less in 500 steps).
* Phase 2: the arm's ADD176 argv unchanged, except `--init-ckpt` points at phase 1's checkpoint.
* **New trainer flag** `--train-only <prefix>` (default empty = all train), in a tree copy `tree_a183` (= `tree_b2` plus this flag only). It needs a G-DVB entry, so the built model's trainable set must equal the flag's.
* **K-B2 lineage clause (coordinator decision, 2026-12-10).** The DAgger bank's on-policy check (K-B2) refuses any `--init-ckpt` other than the bank's generator RH_s<b>.
  * Phase 2 therefore accepts exactly one hop: an init written by a `--train-only` run whose own recorded init is the bank's generator. Every other init is refused as before, and three negative controls pin this.
  * The phase-1 adapter moves the policy slightly away from the bank's generator. This is the same kind of departure ADD176's INT already had: its bank states were made by RH on frozen tokens. It is stated here, not corrected.

## 3. Arms (4 runs, pod, under the flock)

| arm | phase-1 tokens | phase 2 | bases |
|---|---|---|---|
| **INTW** | E1_s0 cache (`cache_int`) | INT's argv, init = phase 1 | RH_s0, RH_s1 |
| **CTLrW** | E0 pod cache (`cache_ctlr`) | CTLr's argv, init = phase 1 | RH_s0, RH_s1 |

CTLrW gets the same extra adapter steps, so the primary pair moves the encoder alone.

## 4. Reads (the ADD176 read stack, copied; frozen readers unedited)

* Box-2 rollouts reuse ADD176's eval-141 re-encodes and settings. Read by `read_acfam_a176.py` copied to `_a183`.
* **Primary:** INTW − CTLrW per base, pooled, paired episode-cluster bootstrap B 2,000. Floor: CTLb − CTL (ADD156).
* **Beside, deciding nothing:**
  * INTW − INT (did the warm-up remove the yaw cost);
  * CTLrW − CTLr (what the warm-up does on unchanged tokens);
  * INTW − CTLr.

## 5. Names (ADD176's three rules, word for word, with INTW and CTLrW in place of INT and CTL)

INTW-HELPS / INTW-NO-COST / INTW-COSTS.

## 6. Outcomes and next levers (committed before any number)

| outcome | next lever |
|---|---|
| INTW-HELPS | the scaled run the PI reserved (ADD176 section 7 row 1), with the warm-up in the recipe |
| INTW-NO-COST | the cost is gone, but the planner does not use the distance. The ADD176 NO-COST lever: the distance as an auxiliary on the stage-B state (ADD175 section 7 row 2, joint form), own card |
| INTW-COSTS on yaw rate again | the cost is not the adapter's start. Diagnose INT vs CTLr per window (yaw-rate error against lead distance and curvature bins, T1-kin dumps in hand, 0 GPU) before any further GPU |
| INTW-COSTS on another family | that family decides the next card |

## 7. Controls (each must read its known value, or nothing is named)

* **r1 reach:** in phase 1, after one real-data step, every `adapter.*` parameter has a non-zero gradient. Every other parameter has no gradient and exactly equals RH. The zero control is exact.
* **r2 mutation:** with the flag's filter removed, r1 must go RED.
* **r3 phase 2:** phase 2's step-0 weights equal phase 1's checkpoint bit for bit.
* **r4 argv:** phase 2's argv equals ADD176's arm argv except `--init-ckpt` and `--out`. The token-diff set is asserted.
* ADD176's eval-cache and engine controls, unchanged.

## 8. Compute (ESTIMATED from ADD176's MEASURED rates: 14 to 15 GPU-min per 3,000-step run)

| item | where | estimate |
|---|---|---|
| tree_a183, flag, tests, selfcheck | dev box CPU + pod CPU | $0 |
| 4 x phase 1 (500 steps, adapter only) | pod GPU | ≤ 4 x 3 min |
| 4 x phase 2 (3,000 steps) | pod GPU | 4 x 15 min |
| smoke | pod GPU | ≤ 5 min |
| 4 T1-kin rollouts | box 2 | ~40 min, as ADD176 |
| **line granted by the PI 2026-12-10: 5,400 GPU-s (1.5 GPU-h)**; STOP when realised + projected exceeds it | | |

The pod caches `cache_int` and `cache_ctlr` (~63 GB each) must stay on the pod until this card is read.

## 9. What would make this card wrong (stated in advance)

* One cell on two bases is near this rig's one-run false-positive rate for "separated" (H-ESTIM-SEED-1). INTW − INT is therefore read beside, and a vanished cost on one card is not proof that the adapter caused it.
* 500 steps at 3e-4 is a single setting. If the adapter has not converged, r1 to r4 will not show it. The phase-1 loss curve is reported.
