# PREREG: speed_v1 at a higher dose on the deep bank (H-ST-DOSE-1, arms T9_s0 / T9_s1, MM, 2026-12-06)

Written before any T9 training, rollout or statistic. It needs a PI GPU go (`PI_CARD_LONGITUDINAL.md`); until then only CPU kit work runs.

## Why this arm (MEASURED)
* H-ST-SPEEDDB-1 = **SPEEDDB-NO-EFFECT**: speed_v1 at p 0.1 on T6's deep bank moved the aged along excess by +0.0375 m [-0.027, +0.101];
  the share of the own speed gap kept did not move (0.9467 vs 0.9462).
* H-ST-TRAINFIT-1 = **LABEL-NOT-LEARNED**: on the 6 s rows it trained on, T8 fits its own speed_v1 target no better than T6
  (+0.283 m [+0.192, +0.368] against E(T6) 12.48 m). Committed meaning: at p 0.1 the dose / optimisation is the binding limit.
* Every label arm so far (RL, T7, T8) ran `--dagger-p 0.1`; speed_v1 replaced 7.9 % of T8's training rows.

## Arms
`T9_sK` = `T8_sK`'s argv of record with exactly: `--out` -> `runs/T9_sK/train`, and `--dagger-p 0.5` in place of `0.1`. Same tree
(`tree_recov`), bank (T6's, ticks 1, 2, 3), label speed_v1, 3,000 steps, seed, init, union, gate, readout. Control: `T6_sK` (banked dumps,
replay records). The dose is 0.5, not the 0.3 first written on the card: a null at five times the dose rules the dose out as the limit,
where a null at three times would leave "more dose" open. Fixed before any D1 data.

## Data and instrument
As `PREREG_SPEEDDB.md` (same rollouts, replays, own-pose cells, floor), and the train-row fit read `trainfit/trainfit.py` unchanged, run
with T9 in the T8 slot.

## Primary
`D_T9 = mean_w (along_excess_w(T9) - along_excess_w(T6))`, paired by (seed, window), seeds pooled, episode-cluster bootstrap over
episodes, B 2000, rng seed 0, 95 % percentile. Floor `F` = 0.248 m (T6 seed spread, H-ST-STATEPART-2).

## Names (fixed now)
| name | condition |
|---|---|
| DOSE-LOWERS | upper CI of D_T9 < -1.0 m, AND D_T9 < -F, AND both per-seed D below 0 |
| DOSE-NO-EFFECT | the whole CI inside (-1.0, +1.0) m |
| DOSE-RAISES | lower CI of D_T9 > +1.0 m |
| UNRESOLVED | otherwise |
| BLOCKED | a control fails |

## Secondary named read (attribution)
`trainfit.py` with T9 vs T6, tick 3, the bars of `PREREG_TRAINFIT.md` with E(T6) = 12.48 m from H-ST-TRAINFIT-1's rows:
LABEL-LEARNED (upper CI < 0, D_fit <= -3.12 m, both seeds < 0) / LABEL-NOT-LEARNED (CI inside +-1.25 m) / UNRESOLVED.

## Meaning (committed)
| primary | secondary | next |
|---|---|---|
| DOSE-LOWERS | any | the lever is found; check the route read (a gain carried by v_cam is T1-kin-only), the fresh guard below, then titrate the dose |
| DOSE-NO-EFFECT | LABEL-LEARNED | a transfer limit: the label is learned on bank states and does not change the rollouts; next: L2 (target-speed design) |
| DOSE-NO-EFFECT | LABEL-NOT-LEARNED | five times the dose does not teach it: not a dose limit; next: L2 |
| DOSE-RAISES | any | report it; next: L2 |

## Route read, controls, beside
Exactly as `PREREG_SPEEDDB.md` with T9 for T8: route read (v_own, v_cam, v_scene) with every name; controls C1-C5 (C5: speed_v1 replaced
rows > 0 at each tick in the trainer's own selfcheck, AND the training summary's dagger_label_replaced share of dagger_rows >= 0.30, i.e.
the dose reached the batches); beside the four families T9 - T6, aged and fresh, STRATEGIC in full.
**Fresh guard (reported with every name):** every fresh four-family cell where T9 is separated worse than T6 is listed with its value
and interval (PI: report every failing row). A higher dose displaces human rows, so fresh driving can lose.

## Stated guess before data (HYPOTHESIS)
Secondary: tick-3 D_fit between -1.0 and -4.0 m. Primary: D_T9 between -0.3 and -1.5 m, i.e. more likely UNRESOLVED or NO-EFFECT than LOWERS.

## Scope and cost (ESTIMATED from T8)
T1-kin/hb0.2, logged frames, no T2 claim. Dev-box GPU: 2 smokes (~9 min each, mostly labelling) and 2 trainings (~26-41 min each) under
the shared lock, about 1.1-1.5 GPU-h in all; CPU: 4 rollouts (~10-16 min each), 2 replays (~9 min each), the read (~1 min) and the
train-fit read (~35 min).
