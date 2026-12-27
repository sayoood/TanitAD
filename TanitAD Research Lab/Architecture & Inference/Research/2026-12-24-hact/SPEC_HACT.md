# HAct: a hierarchical world model that scores the plans (strategic, tactical, operative)

PI request, 2026-12-24: combine ActWorld-JEPA with the hierarchies of H-JEPA and of Hierarchical Planning with Latent World Models (HWM), build on v8F's results (inverse dynamics, the partial hierarchy gain, no representation collapse), and keep our definition of the three levels.

What was kept from the v8F paper, and what was not: `V8F_KEEP.md`. The test: `PREREG_HACT.md`.

Code: `stack/tanitad/models/hact.py` (13.6 M parameters), tests `stack/tests/test_hact.py`. The module is off by default: nothing in `tanitad` imports it yet.

## 1. The idea in five lines

1. The driving model proposes candidate plans and its own ranking (refcv10: 149 plans, 6 s).
2. Three world models, one per level, each imagine the future **under each plan**.
3. Intent flows top-down: strategic to tactical to operative. Prediction and evidence are built bottom-up: each upper level reads the states and pools the actions of the level below.
4. Each level judges what its horizon can see and adds a small, bounded, confidence-weighted adjustment to the ranking.
5. The plan with the best corrected score is driven. The plan's geometry is never changed.

## 2. Levels (PI definition kept)

| level | step | looks ahead | state | what it judges |
|---|---|---|---|---|
| **O**perative (up to 2 s) | 0.5 s | 2 s (trained to 3 s) | 4×10 tokens | is the path itself fine: drivable area, comfort |
| **T**actical (up to 6 s) | 1.0 s | 6 s | 2×10 tokens | interaction: collision, time to collision |
| **S**trategic (6 s and more) | 2.0 s | 6 s along the plan, then 2 s with its own route action (8 s) | 1×10 tokens | progress along the commanded route |

The strategic level gets the navigation command and hands a latent intent plus a goal point (metres) to the tactical level, which does the same for the operative level. Each level also states its goal in plain units: position (m), speed (m/s) and stop yes or no at its horizon. A lower level's loss does not rewrite the goal it was given.

## 3. What comes from where

| part | source | in the code |
|---|---|---|
| One imagined future per candidate plan | ActWorld-JEPA Eqs. 1 to 3 | `imagine`, `LevelWM.rollout` |
| Current and future fused, bounded residual on the base score, confidence gate | ActWorld-JEPA Eqs. 4 to 10 | `LevelScore` |
| Levels built on the latents of the level below, macro-actions pooled from finer actions | H-JEPA Eq. 1 | `states`, `actions` (reuses `hjepa.MacroActionEncoder`) |
| Collapse guard and inverse dynamics at every level | H-JEPA Eqs. 3 and 8; v8F weights 0.08 and 100 | reuses `hjepa.SIGReg`, `hjepa.IDMHead` |
| Top-down latent subgoals | HWM section 2.1 | `Intent` |
| Grid state instead of one mean vector | v8F (lead gap R² 0.55 against 0.24) | 4×10 tokens |
| Longer rollouts in training than in scoring | v8F finding R1 | `h_train` |
| Where the lead vehicle is, seen from every plan | v8F lead head, extended | `LeadHead` |
| Motion from two frames, 0.5 s apart | v8F: one pooled frame does not show closing speed | `states` |

**Five deliberate differences from the papers**
* *Nothing is searched in latent space.* Macro-actions are always encoded from real candidate plans. An upper level can therefore not ask for something the lower level cannot do, which is the failure "Mind the Gap" (2607.12547) reports for naive hierarchies.
* *Trained on true outcomes.* ActWorld-JEPA trains its selection to pick the plan closest to the human. We know the true NAVSIM sub-scores of every candidate, so the loss is the expected true score that is missed. Reason: the plans NAVSIM scores best are further from the human than our picks (row `E-NS-HEAD`).
* *The plan reads the fused tokens.* The paper averages them. On a toy world averaging lost where things are, and every variant picked one fixed plan for all scenes.
* *The imagined future is checked per plan.* A world model trained on logged drives only sees the action the driver took. We add what each candidate would have led to: the position of the lead vehicle seen from that plan's own pose, exact on NAVSIM because the lead follows its logged track. The head that reads it is not told the plan, so the answer must be in the imagined state. On synthetic data the imagined lead moves with the plan by 0.8 to 0.95 of the true amount, and by about -0.2 when the futures are swapped between plans. The lead is the same for all plans of a scene, so this shows that the plan is in the imagined state, not that the lead is forecast well.
* *Each level answers for its own sub-scores*, so an error can be traced to a level.

## 4. Why this differs from the attempts that failed

| earlier attempt | result | what is different here |
|---|---|---|
| World model ranks plans by distance to a goal (`H-V8F-BETA-1`) | about 2 m worse | outcome is learned from true scores; no distance to a goal |
| Scorers without a future on refcv10 (`L7-NS-0`, `L7-NS-2`, R10-SCR, SCR-REWEIGHT) | bars missed; safety bought with progress | imagined future per plan; the base ranking stays the anchor; the loss is the full score, so lost progress costs |
| World model as a pure training aid (`H-MINI-WM-1`, and every v8F arm, row 286) | no gain | the world model is read at inference |
| Re-ranker trained on scenes the base model was trained on (`L7-NS-2`) | did not transfer to held-out scenes | it never sees the base model's features; the base ranking is hidden in half of the training scenes; the deciding read is on held-out drives |

## 5. Data

Thor holds what is needed. NAVSIM training scenes are continuous drives at 2 Hz, so the future frames of a scene are the present frames of the next scenes. MEASURED 2026-12-24 on `TOKEN_INDEX_A1.json.gz` (99,824 scenes, 1,154 logs): real future frames without a gap to 2 s for 44,723 scenes, to 4 s for 19,384; 9,942 scenes have the frames at 1, 2, 3, 4 and 6 s, and 5,275 at 2, 4, 6 and 8 s. Missing frames are masked and never enter the loss.

The tracks of all other vehicles to 5 s are in the same metric cache as the scores (checked on one scene: 51 steps of 0.1 s).

True sub-scores of any plan come from the banked NAVSIM metric cache through the existing `refcv10_labeller.OnlineLabeller`.

## 6. Admissibility

Inference reads two camera frames, the navigation command, measured ego motion, the candidate plans and the base ranking. No label, no future frame, no situation-classifier output. A test pins this: replacing every future frame and every label leaves the score unchanged.

## 7. What is not in this version

* The candidates are not re-imagined from the model's own driving states (v8F's own-state training). NAVSIM has no camera frames for other paths. This comes back in the simulation step.
* The strategic level's clock runs to 8 s, the lower end of its band (6 to 30 s, PI 2026-11-08). Longer futures DO exist: 82 % of the training scenes are followed by at least 30 s of recording (MEASURED 2026-12-27; this line said "few" until then, see RETR-2026-12-27-HACT2-HORIZON). In HAct 2 the step at 8 s is neither taught nor read.
* One front camera. More cameras follow if the test passes.

## 8. Timing trial on Thor (MEASURED 2026-12-24, 186 s in total, inside the approved 30 minutes)

| | |
|---|---|
| Image features (DINOv3-L, 416×1024) | 46 ms per frame |
| Training step, 32 plans per scene, batch 32 | 24.1 ms per scene, 9.6 GB (control without imagination: 5.8 ms) |
| Training step, 64 plans | 41.5 ms per scene, 18.1 GB |
| Scoring all 149 plans of one scene | 30 ms (32 or 64 plans: 17 ms) |
| True scores of 149 plans | 0.10 s per scene on 10 CPU workers |

Features plus scoring take about 76 ms per scene. The base planner's own time was not measured with them, so the 100 ms budget is not shown yet. Feature timing used random weights, which do not change the speed.

Raw values: `trial/TRIAL.json` (first version of the module: features and true scores) and `trial/TRIAL2.json` (final structure: training step and scoring).
