# Test card: HAct 2, plans scored by an imagined ground map on three clocks (H-HACT2-1)

Frozen 2026-12-25, before any training of the arms below. PI go, 2026-12-25: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score". The sha256 is in `PREREG_HACT2.md.sha256`. Diagnosis: `DIAGNOSIS_HACT_WEAKNESS.md`. Code: `stack/tanitad/models/hact2.py`, trainer, gate and reader `stack/scripts/hact2_*.py`.

## 1. What is new against PL (navtest 89.7)

| level | clock, reach | answers for |
|---|---|---|
| operative | 0.5 s, to 2 s | off the road, collision, too close, against traffic, at 0.5 to 2 s |
| tactical | 1 s, to 6 s | the same at 2.5 to 4 s, where all failures of PL's picks lie |
| strategic | 2 s, to 8 s | how far the reference driver gets in 4 s (progress), how much the turn command counts here, where the driver will be |

* The state is a map of the ground in the car's frame, 40 x 24 cells, 2 to 94 m ahead, built from two pictures 0.5 s apart. The earlier picture is laid over the present one with the measured motion, so what stands still coincides.
* The world model rolls that map forward, once per level and scene. It is trained on where road users really were (logged boxes), on what the later picture shows there, and against collapse (spread, inverse dynamics, from v8F). Pull of the terms on the shared layers, measured on 120 trial steps: choosing the plan 0.77, failure times 0.40, road users 0.42 in sum, later pictures 0.58 in sum, goals 0.19 in sum; spread and inverse dynamics were set so that they pull with a few percent of planning (in the first world model they pulled 778 times harder than planning).
* Every plan reads the imagined map where and when its car gets there, plus the present picture at the same points (PL's gain).
* A good pick is now: the true score, minus 5 points when the turn command is not followed, minus 5 for driving against traffic, minus 1 per metre from the human's place after 4 s.
* In half of the training scenes the planner's own ranking is hidden (as in PL). The planner trained on these scenes; on streets it never saw, PL is as good without its ranking (R1: -0.01 [-0.38, +0.39]), on its training scenes it is not (R2: -0.43 [-0.68, -0.18]; `thor/lean.py`).
* The goal of every level also reads the whole present picture: traffic lights hang above the road, a ground map cannot hold them.
* Inference reads two pictures, the camera, the turn command, measured motion, the plans and the planner's key. No label, no later frame, no situation class (tests pin it).

## 2. Arms

| arm | imagined map | training scenes | passes, seeds |
|---|---|---|---|
| **Wa** | yes | 25,163 (those of PL) | 10, seed 0 |
| **Ca**, matched control | no: every plan reads the PRESENT map at its future places; all else equal | the same | 10, seed 0 |
| PL (exists) | no | the same | seeds 0, 1 |
| **Wf** or **Cf** | the winner of Wa and Ca | all 83,000 left after taking out D, R1 and R2 | 8, seeds 0 and 1 |

Planner and image encoder stay frozen. Other values: `RECIPE` in `hact2_gate.py`; each run needs its launch-gate PASS.

## 3. Sets

D: 8,424 scenes of 26 recordings that no HAct training, R1 or R2 touches. **All choices are made on D.** R1 (2,089 scenes, 30 logs) is the gate before navtest. navtest is read once, with the final arm. The planner itself was trained on D's scenes (as on R2's), so levels on D are not comparable with navtest.

All numbers: NAVSIM v1.1 PDMS, open loop, non-reactive, true scores of the picked plans.

## 4. Bars (paired bootstrap over logs, B 2,000; "seeds" means the mean of the training seeds on one draw)

Stage 1, on D:
1. **World model:** Wa minus Ca at least +0.5 PDMS, interval above 0. And the imagined road users at 1 to 6 s must be closer to the truth than the model's own present map left as it is (tactical level on D, `hact2_read.py wm`, interval above 0), and Wa reading the future of a randomly drawn other scene must lose (interval below 0).
   *Luck of the run:* the interval answers for another draw of drives, not for another training run, and each arm has one. PL's two seeds on D show how far two runs of one recipe lie apart. If Wa minus Ca is below twice that distance, seed 1 of both arms is trained before anything is claimed.
2. **Design:** the better of Wa and Ca minus PL at least +0.5, interval above 0.

Stage 2, final arm F:
3. F minus PL on D at least +1.0, interval above 0; on R1 not separated worse than PL.
4. **navtest** (only if 3 passes): F minus PL at least +1.0 PDMS, interval above 0; NC, DAC, TTC, EP none separated worse than PL; following of the turn command and traffic direction not separated worse than the planner's.
5. Hierarchy: on D each level's say removed costs points (interval below 0 for each).

**The goal of 95 is stated, not a bar:** navtest is reported against 95 in the first line of the result.

## 5. What follows, decided now

| result | next |
|---|---|
| bar 1 passes | the world model earns its place: the full run is W |
| bar 1 fails, bar 2 passes | the better arm goes to the full run; if that is C, no claim for imagination, and its target is changed (what the reference driver does next, not where others are) before a further test |
| bar 2 fails | no full run on this design: the fault is found on D first; PL on all scenes is the fallback |
| bar 3 fails | navtest is not read |

Expectation, written now: Wa minus Ca +0.3 to +0.8; the better arm minus PL +0.5 to +1.5; the full run another +1; navtest 91 to 92.5. 95 is not expected from this step.

Reported beside, for the final arm: four families with every separated-worse row, cities, distance to training scenes, scenes with score 0, both rules, weights in all.

## 6. Encoder size

Probe before sealing (`thor/enc_fit.py`, `enc_cmp.py`; MEASURED, exploratory): one small path reader, trained on 10,000 scenes, read on D (8,424 scenes, 75 logs), two seeds.

| image cells from | weights of the encoder | whole model | points over the planner on D | against the full ViT-L |
|---|---|---|---|---|
| DINOv3 ViT-L, all 24 blocks (as in PL) | 303 M | 417 M | +3.21 [+2.23, +4.26] | |
| **ViT-L cut after block 14** | **177 M** | **292 M** | **+3.21 [+2.19, +4.28]** | **+0.00 [-0.34, +0.36]** |
| ViT-L cut after block 10 | 126 M | 240 M | +2.44 [+1.50, +3.31] | -0.77 [-1.26, -0.35] |
| DINOv3 ViT-S, all 12 blocks | 22 M | 136 M | +3.03 [+2.01, +4.01] | -0.18 [-0.55, +0.15] |

**Block 14 is taken** (`--tap 14`): nothing lost, and the whole model is under 300 M. ViT-S at 136 M is close and is kept as a later option.

## 7. Cost on Thor

| step | time | basis |
|---|---|---|
| image cells of the first comparison, 41,604 frames | about 0.8 h | MEASURED, running |
| Wa and Ca, 7,860 steps each | about 2 h each | MEASURED 0.7 to 1.0 s per step (imagined arm); the gate refuses a run above 3 h |
| gates, picks and controls on D and R1 | about 1.2 h | ESTIMATED |
| plans, true scores and image cells of the other 57,814 scenes | about 5 h | MEASURED 1 h for 8,424 scenes |
| two full runs, about 20,700 steps each | about 5 h each | ESTIMATED from the step time; the gate refuses a run above 9 h |
| navtest: cells, picks, official scorer, read | about 1.5 h | MEASURED for PL |
| **total** | **about 23 h, once** | ESTIMATED from the rows above |

Before sealing, the code was read by a second reader. Four faults were found and removed before any training: an ended recording was taught as an empty road; the arm with imagination got more side teaching than its control; the motion term could be solved without looking at the pictures; the strategic goal was compared at the wrong second. 18 planted faults: 17 caught by the tests, the last changes nothing but speed.
