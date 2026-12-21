# R10-H detector read on labelled navtest frames (MM 4a3d05, 2026-12-21; PI go "Yes, run it")

Pre-registered in `PREREG_DETREAD.md` (sha256 6798c779..., logged in LOOP_STATE before any score). One diagnostic GPU pass on Thor
(`code/r10h_detread_roll.sh`: R10-H s0 EMA 21,837, sealed navtest bridge argv, inference seed 0, hook `r10h_hierx2.py` unchanged; 1,000 navtest
scenes drawn with seed 20261221; 238 s of GPU, 09:28-09:32Z; Thor idle after). Labels: the scenes' own NavSim test-log `anns`, converted as the
training join (`nt_joins.py`): ego frame, vehicle / pedestrian / bicycle kept (`code/det_labels.py`, CPU on Thor). Scoring: `code/det_score.py`.
No training. Tokens and the label file stay on the dev box and Thor (`nt/thor_read/r10s3h_s0/detread/`).

| head (scope: front 120 deg, 2.5-60 m, abs(y) <= 16 m) | AP@2m [95 % CI] | shuffle control | presence AUROC [95 % CI] | at gate 0.5 | best F1 (threshold, P, R) | centre err med |
|---|---|---|---|---|---|---|
| **3-D box slots (pre-registered)**, 1,000 scenes, 6,983 labels | **0.341** [0.326, 0.356] | 0.020 | **0.890** [0.879, 0.901] | 236 slots, P 0.996, R 0.034 | 0.36 (0.257, 0.38, 0.35) | 1.12 m |
| 2-D agent slots (feed the planner; secondary) | 0.217 [0.206, 0.229] | 0.015 | 0.852 [0.835, 0.867] | 0 slots | 0.27 (0.234, 0.26, 0.29) | 1.26 m |
| 3-D box slots, the 276 reel scenes (secondary) | 0.178 [0.124, 0.379] | 0.003 | 0.916 [0.870, 0.966] | 0 slots | 0.24 (0.239, 0.27, 0.21) | 1.30 m |

CI: log-cluster bootstrap (132 navtest logs; 6 for the reel), 2,000 draws. Vehicles only (3-D): AP 0.314. Controls: C1 shuffle (labels of a scene
from another log) far below; C2 constant presence AUROC 0.5 exactly; C3 labels-as-predictions AP 1.0. Matched median offset dx -0.03 m,
dy +0.02 m: the frame is right (reported, never used to shift).

**Verdict (pre-registered rule): UNDER-CONFIDENT.** The head ranks objects well (AUROC 0.89) and its few slots above 0.5 are 99.6 % correct,
but its presence sits far below the 0.5 gate (recall 3.4 % there).
* ⚠️ The pre-registered recall-ceiling bar (>= 0.60) does not discriminate here: the SHUFFLE control also reaches 0.91, because about 290
  in-scope slots per scene blanket the area. The verdict rests on AP (17x the control) and AUROC; the ceiling is reported, not relied on.
* ⚠️ "Under-confident" does not mean good: AP 0.34 (box) and 0.22 (the planner-facing agent head) with best F1 0.36 / 0.27.
* The planner does NOT hard-gate at 0.5: `refc_agents.AgentTokenEmbed` scales agent tokens by presence (soft; `agent_presence_hard` false in
  R10-H's config). So the low absolute presence is a calibration and display matter. ⛔ CORRECTED 2026-12-21 (RETR-2026-12-21-AGENTLIMIT): this line went on
  "the planner-relevant limit is the agent head's quality"; D-EP2B-SCALE-1 measured a PERFECT agent list at +0.08 [-0.13, +0.29] PDMS through
  this wiring (A1), so a better detector is not the driving lever. The display lever is done in `../2026-12-21-r10h-detector-fit/`.
* Inherited, not made by R10-H: its trainer evals show 4-6 confident box slots for 339 targets and 0 agent slots at every eval from step
  12,500 (warm start) to 21,837.
