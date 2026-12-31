# AMENDMENT 1 to PREREG_R10RL_STAGE0.md

**SEALED by the MM on 2026-12-13, before any probe run on Thor and before any reading.** The card `PREREG_R10RL_STAGE0.md` (sha256 `67b60044f21f04fe4a561375b28418dd63017c14a1ef17df448d31bca55552c1`) stays as it is. This file changes one line of it and adds two facts. No bar, control, measurement, outcome or data set changes.

## 1. The configuration file (card section 2)
* **The card names the wrong file.** It pins the run's own `config.json`, sha256 `37681efdb43a61b7cbc0a00db8fbda0341620e431a808610230209097a95c203`. The bridge's loader refuses that file, because its arguments name training joins that the loader does not accept.
* **Correct file:** the bridge configuration `/home/nvidia/r8ns/ckpt/config.json`, sha256 `796fc41520e4f5d9e7a45e4599dd514dbfb143841ca3dd3aa007d03804d350b7`. All banked A1X-C scores were made with it, so control C1 compares like with like. The checkpoint is unchanged.
* If the base becomes R10-BEV's checkpoint (card section 2, "Exception"), the configuration is the one its own navtest read used. The queue script then refuses to start, because the MM places the hold file `R10RL_HOLD.txt`.

## 2. How the clips are scored (card section 8)
* The probe scored one clip at a time, and the labeller gives one clip to one worker. So one of ten workers was busy. MEASURED on the dev box, one core, 6 clips: 3.2 to 4.9 s for the 318 plans of one sample clip. The probe would have stopped at the card's limit of 1.5 s per clip.
* The probe now scores as many clips at a time as there are workers, while the model works on the next ones. The numbers do not change: identical for any batch size in the tests; on 40 real clips the picks, parity and human scores are identical and no plan score moves by more than 0.0000013 (that rest comes from CPU rounding in the model's own forward).
* The limits stay: 3 Thor GPU-h in total, 1.5 s per sample clip, 0.4 s per pool clip. The time estimate stays at 2 to 2.5 h (ESTIMATED).

## 3. What was already seen (dev box, CPU, 2026-12-13)
A trial ran the real checkpoint on 40 sample clips at seed 0, 4 at seed 1, and 4 pool clips, to find build defects. Seen: that it runs; control values for those clips; the mean shift of the sampled plans. **Not computed and not looked at: R1, R2, L1.**

| trial value (not a reading) | 40 clips, seed 0 |
|---|---|
| probe's score of the pick / banked score | 86.107 / 85.983 |
| mean difference per clip / between the two banked seeds on the same clips | 0.520 / 0.502 |
| zero exploration gives the deployed plans | 40 of 40 clips |
| human plan: no collision and on the road | 40 of 40 clips |

The model ran in 32-bit on a CPU there and runs as trained on Thor's GPU, so C1 to C3 are still decided on Thor.
