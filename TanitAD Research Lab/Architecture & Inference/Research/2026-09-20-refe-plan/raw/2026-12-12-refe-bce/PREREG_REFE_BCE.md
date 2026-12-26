# PREREG: H-REFE-BCE-1. Level 2's scorer recipe with C1's own loss, on the real pool and on real + SimScale

Frozen by the REFe Master Mind on 2026-12-12, before any number of these arms exists. Parent cards: `raw/2026-12-02-level2/PREREG_LEVEL2.md` and `raw/2026-12-04-simscale-pilot/card/PREREG_SSPOOL.md` with AMENDMENT_1. Everything not named here is theirs, unchanged.

## 1. Why
- C1's scorer was trained with plain BCE (`refe/train.py:1882, 1918, 1980`). SAFE-HEAD, EP-HEAD, DATA-SCALE, Level 2, Level 3 and SSPOOL all refitted it with the quality-focal loss, gamma 2. Each card compared against C1, so each of them changed the loss together with its own lever.
- LOSSPROBE (`raw/2026-12-12-sspool-read/`) reads LOSS CONFIRMED on the linear read-out (MEASURED, T0, out-of-fold navtrain, 185 logs): BCE minus focal +1.551 [+1.303, +1.800] PDMS at step 2000; the BCE refit stays at C1's level (+0.037 [-0.042, +0.115]).
- So the data lever (SimScale) and the capacity lever (the 4.3 M-parameter scorer stack) have not had a fair test.

## 2. Arms
One changed flag against SSPOOL: `--gamma 0.0` in place of `--gamma 2.0`. With gamma 0 the loss is the mean BCE over the six rows.

| arm | pool | comparator already banked |
|---|---|---|
| L2P_BCE (s0, red) | real, 7,760 tokens, metadata-route labels | L2P_S0RED, gamma 2 |
| SS_BCE (s0, red) | union, 27,760 tokens | SS_S0RED, gamma 2 |

Seed 0, 2,000 steps, batch 8, lr 5e-5, warm-up 50, weight decay 0.01, saves 0 / 250 / 500 / 1000 / 2000, precision setting (b), 5 log-folds + full, the A5000 pod. L2P_BCE runs first. OOF and CV read the judge index only. Scoring several saved steps in one OOF pass is allowed if it gives the same logits as one pass per step (checked on 64 tokens, bit-equal).

## 3. Launch
A PASS token per arm from `launch_gate.py` under a new profile in which gamma 0.0 is registered. `l2_gamma_off` does nothing at gamma 0, so the gate needs its mirror: an arm that builds gamma 2.0 under an argv that says 0.0 and must make G-DVB FAIL.

## 4. Reads
T0, out-of-fold PDMS on tracked navtrain labels; `cv5m` unchanged; paired log-cluster bootstrap, 107 logs, 10,000 draws, seed 20260927. One training seed: the interval answers "another draw of logs", not "another training run".

Controls (any failure = INVALID): the parents' CTRL-STEP0, CTRL-FROZEN, CTRL-CV, CTRL-OOFREAL, and CTRL-RED (red chooses step 0).

## 5. Committed outcomes
1. **SS_BCE or L2P_BCE is `cv5m`-eligible.** The navtest read opens for that arm under SSPOOL's bars, unchanged. Seed 1 is trained before any ADOPT. If both are eligible, SS_BCE is read and L2P_BCE is its comparator.
2. **Neither is eligible.** NULL-CV, navtest stays closed. Then, each on its own line:
   - *Loss at full stack:* CONFIRMED iff L2P_BCE minus L2P gamma 2 at step 2000 has CI-lo > 0 and L2P_BCE's gain is above -0.5.
   - *Data:* SS_BCE minus L2P_BCE at step 2000. CI-lo > 0 = more data helps, which supports the F-RJ5 download. CI-hi < 0 = SimScale data hurts even under the right loss. Otherwise = no data effect shown, and F-RJ5 stays unsupported by this evidence.
3. **L2P_BCE's gain at step 2000 is at or below -0.5.** The loss is not the only cause at this capacity. The next lever is the step size (lr, batch), not data.

Next arm if outcome 2 holds with both gains within +-0.5 of C1: the scorer is at its ceiling on these labels and proposals. The next lever is then outside the scorer, in the proposal set (out-of-fold oracle 99.4 against C1's 94.6).

## 6. Cost (ESTIMATED)
Training 2 x 5.4 GPU-h at 9.7 s/step; OOF 2 x 2.3 to 11.5 GPU-h depending on the one-pass check. Existing pod, no download, no new spend item. Four metric families: not computed unless navtest opens; the out-of-fold sub-scores are the only read before that.
