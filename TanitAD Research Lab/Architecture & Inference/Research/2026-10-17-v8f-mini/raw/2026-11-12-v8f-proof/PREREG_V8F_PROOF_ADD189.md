# PREREG ADD189 — does the lead distance reach the world-model state? (diagnostic, no training)

**Status: FROZEN 2026-12-14 by the coordinator, before any state of these models was read for the lead gap.**

## 1. Why

* The lead vehicle is the open gap of the v8 world model. With the frozen encoder its 2 s gap change is not readable from the state: a reader calibrated jointly on gap and ego speed fails its known-answer test at levels 2 and 3 (`next_arms/a188_design/gapread2.txt`, T0; gain 0.06 to 0.11 per metre, speed leaking into gap by several m per m/s with intervals from −13 to +15 and wider). So "does it imagine the gap correctly" cannot be answered on these states (row 280).
* The distance-trained encoder E1 makes the lead distance readable from the TOKENS at 30 to 60 m on three encoder seeds (dR² about +0.27, rows 253 to 255). ADD176 fine-tuned stage B on those tokens (INT_s0, INT_s1) and read only the driving families (INT-COSTS, row 256). Its mechanism read was never built.

## 2. Objects (all exist; no training)

INT_s0, INT_s1 on E1_s0's 4 x 10 tokens; references CTLr_s0, CTLr_s1 on E0 (frozen encoder) tokens. Eval-141 is re-encoded with E1_s0 (141 clips, one short box-2 job; the E0 eval cache is the existing one, which ADD176 reproduced exactly).

## 3. Read (T0, logged frames, CPU)

For each model and each stage — adapter tokens (clip-frame mean), L1, L2, L3 — a ridge reader of the lead gap (0 to 60 m, lead present), out of fold by clip, five folds, as ADD155. Quantity: **dR² = R²(state + ego) − R²(ego)**, ego = speed, acceleration, yaw rate. Contrast INT − CTLr per base, paired clip-cluster bootstrap B 2,000. Beside: the same at 30 to 60 m; closing speed; A3 lead-gap skill at 2 s and 6 s; the joint change reader of `gapread2.py` with its known-answer test.

## 4. Names, first matching

| # | name | condition | committed next lever |
|---|---|---|---|
| 1 | `LEADSTATE-INVALID` | a control fails | fix it first |
| 2 | `LEADSTATE-REACHES` | dR² contrast at L2 has a lower bound above 0 on both bases | the distance survives into the state: the next arm trains the world model to IMAGINE it (lead auxiliary on imagined states, E1 tokens, R1 if ADD188 carries) |
| 3 | `LEADSTATE-STOPS-AT-L1` | lower bound above 0 at L1 on both bases, not at L2 | the loss is in the level-2 encoder: a lead auxiliary on the encoded L2 state |
| 4 | `LEADSTATE-STOPS-AT-TOKENS` | above 0 at the adapter tokens on both bases, not at L1 | the loss is in the level-1 encoder: the auxiliary goes on L1, and ADD183's adapter warm-up stays parked |
| 5 | `LEADSTATE-ABSENT` | anything else | stage B does not take the distance up at all: an adapter-level distance loss in the fine-tune |

Every row needs E1 tokens for the 14,512 training clips before a training arm can run. That re-encode cost 13.9 pod GPU-h for two caches (measured) and must be re-priced for box 2; it is a decision for the PI if it needs money.

## 5. Controls

E1's raw tokens must read the distance above E0's (positive control, lower bound above 0 at 30 to 60 m); clip-permuted gap labels read dR² ≤ 0.02 in absolute value; INT and CTLr checkpoints match their banked sha256; the E0 eval cache is used unchanged.

## 6. Limits

T0 diagnostic; never driving performance. Two bases, one encoder seed, one fine-tune seed. It says where the distance is readable by a linear probe, not whether the planner uses it; a linear miss is not proof of absence.
