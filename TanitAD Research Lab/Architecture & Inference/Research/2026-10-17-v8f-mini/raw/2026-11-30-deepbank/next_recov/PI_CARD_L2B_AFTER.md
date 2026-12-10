# PI card: after L2B read B-NO-EFFECT, which along arm next? (MM, 2026-12-09)

## What the read says (MEASURED, `next_recov/l2b/RESULT_L2B.json`)

- Tier T1-kin/hb0.2, aged P30, readout K. Paired episode-cluster bootstrap over 141 episodes, B 2000, seeds pooled. Every control passes. C1 is reported as FAILED and does not gate; C1-full passes.
- D_B = L2B − T6 along excess: **−0.035 m**, CI [−0.108, +0.037], seeds +0.022 / −0.092. Name: **B-NO-EFFECT**.
- Four families, L2B − T6:
  - aged: all four NOT-SEPARATED.
  - fresh: only one cell separates, yaw-rate MAE −0.255 deg/s, which is BETTER. The STRATEGIC goal-point cells at 30, 50 and 80 m are NOT-SEPARATED.
  - fresh guard: no cell is worse.
- β (speed-gap persistence): L2B 0.947, T6 0.946. The plan still keeps its own speed gap.

## Why (MEASURED diagnostic, `next_recov/l2b/diag/`, not pre-registered)

- **The trained head is near-silent.**
  - Its output, median |dv_hat|, is 0.019 m/s on seed 0 and 0.013 m/s on seed 1. That moves the plan by 0.08–0.11 m at 6 s.
  - The speed gap it is meant to cancel has a median of 1.33 / 1.29 m/s, so the head outputs about 1 % of what it would need.
  - Source: `DIAG_DVHAT.json`, every dv_hat on the first 20 grid clips, 1,080 values per seed.
- **The cause is the training signal, not the head's form.**
  - At `--dagger-p 0.1` only about 9 % of training rows start from the model's own state (294 of 3,200 per log interval). Those are the only rows where the gap exists.
  - The head has no loss of its own; it learns only through the plan loss.
- **T9 points the same way.** It used the same data at dose 0.5 and is still the only lever that moved this gap: −0.54 m, both seeds.
- **So the pre-approved B-a would most likely fail the same way.** The constant-acceleration form (½·â·t²) would see the same diluted signal.

## Options (each 2 arms on the dev box, then the CPU read about 3 h)

| | arm | what changes | cost | needs |
|---|---|---|---|---|
| **1 (recommended)** | **B-hd**: the L2B head at T9's dose | T9's argv plus `--along-head on`; control **T9**, whose banked dumps exist. No new code: both flags already pass the launch gate. | ~0.7 GPU-h (T9 took 1,160–1,320 s per arm) | your go: a new dose for this head |
| 2 | B-a, as pre-approved | constant-acceleration form at dose 0.1, control T6 | ~0.5 GPU-h plus a code patch | nothing (pre-approved) |
| 3 | B-s: a supervised head | the head gets its own loss toward the recovery speed (logged minus own speed, a label from the logged future) | ~0.7 GPU-h plus a loss patch | your go: a new loss term |

B-hd is the cheapest arm that tells the two causes apart:
- If the head speaks at dose 0.5 (|dv_hat| near the gap) and D moves beyond T9, the cause was the diluted signal.
- If it stays silent, B-s's direct loss is the next lever.

The prereg will fix bars, floor, names and the dv_hat measurement before any data. The dv_hat measurement becomes a registered beside read.

## PI answer (2026-12-10T06:03:42Z, chat)
"B-hd (head at dose 0.5)". Go for option 1: B-hd_sK = T9_sK argv + `--along-head on`, control T9, 2 arms on the dev box (~0.7 GPU-h) and the CPU read.
