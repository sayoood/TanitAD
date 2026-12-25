# Test card: HAct 2 without the free correction (H-HACT2-2)

Frozen 2026-12-25, before any training of the arms below. It follows the first card (`PREREG_HACT2.md`, section 5: "bar 2 fails: no full run on this design, the fault is found on D first"). PI go, 2026-12-25: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score". The sha256 is in `PREREG_HACT2B.md.sha256`.

## 1. What was seen before this card (D, 8,424 scenes, 75 logs; MEASURED, NAVSIM v1.1 PDMS, open loop, one training seed)

Arm Wa0 of the first card (with imagination) was trained and read. Ca0 (its control) was still training when this card was sealed.

| reading of the same trained Wa0 | PDMS | against PL (91.79) |
|---|---|---|
| as trained | 92.03 | +0.24 [-0.41, +0.87]: bar 2 not met |
| own predictions put together by a fixed rule (below) | 92.95 | +1.16 [+0.51, +1.86], chosen on D |
| rule searched on four fifths of the logs, read on the fifth left out | 92.78 | +0.99 [+0.38, +1.63] |

* **The fault:** the score of a plan was its predicted true score plus learned extras: a free correction per level, a pull towards the model's own guess of the human's place, a learned weight for the planner. These extras were taught by the planning loss on 25,163 scenes, and on new drives they cost about 0.9 points.
* **The predictions themselves are honest:** the stated chances of leaving the road, of a collision, of coming too close and of driving against traffic match the truth in every tenth, on training scenes and on D (`thor/calib.py`).
* **Too few scenes:** over the planner the model gains 8.3 points on its own training scenes and 5.2 on D (same rule; `thor/gap.py`).
* **Imagination is in use:** road users 1 to 6 s ahead are 9 to 27 % closer to the truth than the present map left as it is; with the future of a random other scene Wa0 loses 14 points (as trained). Under the rule each level's say counts: O +0.27, T +8.81, S +1.03, all separated from 0. None of this answers bar 1; only the trained control does.

## 2. The change

`--say factors`: score = predicted true score (not off the road x no collision x (5 progress + 5 distance kept + 2) / 12) - 0.05 if the plan does not follow the turn command - 0.05 x chance of driving against traffic + 0.05 x the planner's standardised ranking. The levels speak only through what they predict: O what goes wrong up to 2 s, T from 2.5 to 4 s, S how far the reference driver gets. The free correction, the learned weights and the pull towards the guessed human place are gone (their parameters are frozen and have no say). The price per metre from the human leaves the target too (`--p-hum 0`), because no part of the score can answer it; the distance is still reported.

## 3. Arms (25,163 scenes, 10 passes, seed 0; all other values as in the first card)

| arm | imagined map | planning loss |
|---|---|---|
| **Qa** | no | yes |
| **Na** | no | no: every prediction is taught by its own label only |
| **Pa** or **Ma** | **yes** | as the better of Qa and Na |

Choice of the teaching, on D: the higher PDMS of Qa and Na. If they lie closer than 0.44 points (twice the distance of PL's two seeds), the planning loss stays.

## 4. Bars

The first card's bars and rules hold with these arms in place of Wa and Ca: (1) imagined minus its control at least +0.5 on D, interval above 0, with the same three side conditions and the luck-of-the-run rule; (2) the better of the two minus PL at least +0.5 on D, interval above 0; then the full run on all scenes with bars 3 to 5 unchanged. Nothing in the score is tuned after this card. Arms are read as trained.

Beside them, declared exploratory: Wa0 and Ca0 of the first card under the fixed rule on D, and once on R1, where the rule was not chosen.

The data of the further 57,814 training scenes is being prepared now; every outcome needs it (the full run, or PL on all scenes).

## 5. What follows, decided now

| result | next |
|---|---|
| bar 1 passes | the full run is the imagined arm |
| bar 1 fails, bar 2 passes | the better arm goes to the full run; if that is the control, no claim for imagination |
| bar 2 fails | no full run on this design; PL on all scenes |

Expectation, written now: the better arm minus PL +0.9 to +1.5; imagined minus control +0.2 to +0.8; Qa against Na within 0.4. navtest after the full run 91 to 92.5; 95 is not expected from this step.
