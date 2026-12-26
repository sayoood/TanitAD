# HAct PL: where the weaknesses come from and what fixes them

2026-12-25, after NAVTEST-PASS (89.7). PI: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score". Read on R1 and R2 only; navtest was not used. EXPLORATORY; MEASURED, NAVSIM v1.1 PDMS, open loop, unless marked. Scripts `thor/weak1.py`, `weak2.py`, `weak3.py`.

| weakness of PL | cause found | fix in the next version | what it can bring |
|---|---|---|---|
| turn command followed less often, traffic direction kept less often | HAct never learned either. Among the 149 plans one almost always keeps both and scores the same: best plan by score alone follows the command in 78 %, with a price of 5 points per broken rule in **99 %**, at 99.66 against 99.67 points | both rules are part of what a good pick is | rules kept at no loss of score |
| further from the human | the score does not ask for it. The best plan by score ends 3.8 m from the human after 4 s; with a price of 1 point per metre **1.3 m**, at 99.2 points (planner's pick: 1.5 m) | the same price in training, and a stated goal for where the driver will be | human-likeness back near the planner's level |
| progress (most of the gap to Drive-JEPA) | 8.4 of 9.5 lost progress points are plans shorter than the reference driver's drive. HAct never learned that distance; the car's speed alone explains 79 % of it (typical error 4.1 m) | the strategic level states a belief over that distance; every plan's progress score follows by arithmetic | perfect knowledge: +1.9 on R1, +2.5 on R2 |
| collisions and near misses | **all of them happen after 2 s** (20 of 20 failed picks on 532 scenes of R1). HAct sees the present only | an imagined map of road users, one clock per level; every plan reads it where and when it gets there; the tactical level answers for 2.5 to 4 s, step by step | perfect knowledge of collisions, gaps and road: +3.0 on R1, +3.8 on R2 |
| imagination not used | the first world model imagined 40 blurred cells, and no plan could find its own place in them. Path reading fixed exactly this for the present image (+2.7) | the same reading, on the imagined map | the test of the world model |
| leans on the planner's ranking | the planner trained on HAct's training scenes. On R1, which it never saw, PL without that ranking scores the same (94.00 either way); on R2, the planner's own training scenes, 0.43 less | ranking hidden in half of the training scenes (kept from the first version); each level's own evidence has to carry the pick | not measured apart |
| size 414 M | DINOv3 ViT-L is 303 M | cut the encoder after block 14 (177 M): 292 M in all | under 300 M at no loss: +0.00 [-0.34, +0.36] against the full encoder on D |
| takes 55 % of the room on its own training scenes, 34 % on navtest | 25,163 of about 83,000 training scenes used | all of them | up to 2.9 on navtest (ESTIMATED) |

Things that do not help (R1 and R2, no training): averaging two or four finished runs (+0.07, +0.12, intervals across 0), mixing HAct's own sub-scores back in (+0.08, -0.06).

**What 95 needs.** The best of the 149 plans gives 98.8 on navtest, the planner 85.1. PL takes 34 % of that room; 95 needs 72 %. The published papers we hold reach 93.7 (Drive-JEPA) and 91.0 (Hydra-MDP). So 95 is above every published number we can cite. It is the goal, not a forecast.

**A clean set for choosing.** 26 recordings (8,424 scenes, set D) are touched by neither HAct's training, R1 nor R2. Design choices are made on D. R1 stays the gate, navtest is read once, at the end.
