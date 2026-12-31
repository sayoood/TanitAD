# PREREG ADD190 — the lead distance in the world-model state at 30 to 60 m, with enough clips (diagnostic, no training)

**Status: FROZEN 2026-12-14 by the coordinator, before any E1 token of a whole clip of this read set existed and before any model state was extracted on it.** Follows `LEADSTATE-INVALID` (card ADD189, row 284), whose row 1 commits "fix the control first".

## 1. Why

* ADD189's positive control failed by width on eval-141: 1,328 rows with a lead at 30 to 60 m. The same token contrast was found on three encoder seeds with 5,625 rows of 292 clips (rows 253 to 255).
* Seen before this card: every number of `a189/out/RESULT_A189.json`. The 0 to 60 m contrast reads above 0 at the adapter tokens, L1 and L2 on both bases. That read decides nothing here; this card asks the same question on other clips.

## 2. Objects

* Models, unchanged: INT_s0, INT_s1 (stage B fine-tuned on the distance encoder's tokens E1_s0) and CTLr_s0, CTLr_s1 (the same fine-tune on the frozen encoder's tokens E0).
* Read set P: every clip of ADD175's mid read set (`ROWS2_MID.npz`, 292 clips, none of them among E1's 1,200 training clips) whose whole-clip frames are on box 2 (`data/train600-256`) and whose E0 tokens are in `cache_union`. Expected about 185 clips. The list, its count and its sha256 are written before any token is encoded. Fewer than 150 clips: stop, no name.
* Tokens: E1_s0 over the whole clip, by ADD189's re-encode script and route; E0 from `cache_union`, unchanged. Route control: E0 re-encoded on 5 clips of P equals the cache field (max abs reported; above 1e-3 relative L2 = stop).
* These clips are in the training split of all four models. Both sides of every contrast saw them equally; the read is about what the state carries, not about generalisation, and it says so.

## 3. Read (T0, logged frames, CPU)

* Stages as ADD189: adapter tokens (frame mean), L1, L2, L3. Frames t ≥ 10 with a lead at 30 to 60 m (labels of `LAB2_MID.npz`; a stage's rows are those frames).
* Reader as ADD189 with AM1: ridge, alphas 0.1 to 1e6, out of fold by clip, five folds, inner groups by clip. dR² = R²(state + ego) − R²(ego), ego = speed, acceleration, yaw rate over 11 frames. Contrast INT − CTLr per base, paired clip-cluster bootstrap, B 2,000.
* Beside, deciding nothing: 0 to 60 m with the same label source if it exists for P; closing speed; the frame-mean raw tokens E1 − E0; the same read on P and eval-141 pooled.

## 4. Controls (any failure = row 1)

1. **Tokens carry it on these rows:** ADD175 N2's banked out-of-fold predictions at 4 x 10 (`preds4`), restricted to the rows of P: E1_s0 − E0 with a lower bound above 0 at both read seeds. No new fit.
2. **Power of the state reader:** the gap is planted into CTLr's L2 state along one fixed random unit direction, with noise set so that the direction alone reads the gap at R² 0.15 in closed form. The planted minus unplanted contrast must have a lower bound above 0 on both bases. (Planted at R² 0.05 is printed beside as the detection limit.)
3. **No leak:** clip-permuted labels, one-sided as AM1: every dR² ≤ +0.02 and no permuted contrast with a lower bound above 0.
4. Checkpoint sha256 of all four models; E0 route control of section 2; a deliberate break (E0 tokens handed to the INT read) must be refused by the reader.

## 5. Names, first matching

| # | name | condition | committed next lever |
|---|---|---|---|
| 1 | `LEADSTATE2-INVALID` | a control fails | no third repair of this read; the lead line goes to a training arm judged on the families and the headway rows |
| 2 | `LEADSTATE2-REACHES` | contrast at L2 with a lower bound above 0 on both bases | the next lead arm trains the world model to IMAGINE the lead on E1 tokens with R1 |
| 3 | `LEADSTATE2-STOPS-AT-L1` | above 0 at L1 on both bases, not at L2 | lead auxiliary on the encoded L2 state, E1 tokens, R1 |
| 4 | `LEADSTATE2-STOPS-AT-TOKENS` | above 0 at the adapter tokens on both bases, not at L1 | lead auxiliary on the encoded L1 state, E1 tokens, R1 |
| 5 | `LEADSTATE2-ABSENT` | anything else | adapter-level distance loss in the fine-tune, E1 tokens, R1 |

Rows 2 to 5 all need E1 tokens for the training clips (60 GB, about 12 GPU-h of encoding on box 2 at ADD189's measured 34 frames/s, plus the frames). That price is worked out beside this card; money or deleting data is a PI decision.

## 6. Compute and limits

Box 2, under 1 GPU-h (stop line 1 GPU-h), then CPU on box 2. The dev box only drives. T0 diagnostic, never driving performance. One encoder seed, one fine-tune seed, two bases. A linear miss is not proof of absence. Expected before the read: TOK +0.10 to +0.25 on both bases, L1 half of it, L2 uncertain.
