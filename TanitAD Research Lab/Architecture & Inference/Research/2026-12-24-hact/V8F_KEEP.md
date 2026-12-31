# What we keep from the v8F paper (r254) in HAct

PI request, 2026-12-24: "check what we can retain from our v8f paper". Source: `tanitad_4b_paper_r254.pdf` (register rows up to 254, file date 2026-12-05). Every item was checked against the register rows written after it (rows 255 to 289), because some of them change what the paper says.

All numbers are ours (MEASURED). T0 = diagnostic on logged frames. T1-kin = the model drives its own path over logged frames; neither is driving performance.

## Kept, and built into HAct

| from the paper | evidence | in HAct |
|---|---|---|
| Three levels with fixed time bands, goals down, evidence up | six seeds, T1-kin, row 287: critical scenes -0.195 m [-0.340, -0.046]; all scenes -0.092 m [-0.199, +0.016], not separated. Night heading -1.76° [-2.83, -0.83], row 289 | the three levels of the module |
| Grid state instead of one mean vector (theorem T5) | lead gap R² 0.55 / 0.54 against 0.24 / 0.21; no cost in six seeds | 4×10, 2×10 and 1×10 tokens |
| Collapse guard plus inverse dynamics at every level | v8F runs keep their spread; without the guards our toy model collapses (spread 0.002 to 0.015 against 1.8 to 2.1) | same loss modules, weights 0.08 and 100 |
| Residual prediction AND a multi-step rollout loss, together | one-step error 0.87 of a copy on four seeds; the rollout loss alone made it worse (1.9). Longer rollouts: 6 s speed skill +0.035 [+0.009, +0.063], row 283 | `z + f(z)`, rollouts of 3, 6 and 6 s |
| A slow level is worth it only if its one step beats several fast steps (theorem T1) | direct 2 s error is 0.42 / 0.43 of ten composed steps | logged in every run for T and S (`m_jump`) |
| Typed goals | 87 to 89 % of the tactical headroom sits in the continuous constraints, mostly target speed, and in missed stops | each level states position, speed and stop at its horizon |
| Detached goals between levels | reproduced 0 to 2 s gain | `down_detach` |
| A supervised head that reads the lead vehicle | gap R² 0.54 to 0.74, presence AUROC 0.90 to 0.92, no cost | `LeadHead`, extended to every candidate plan |
| Start exactly at the baseline (floor identity) | every learned gain is measured against it | untrained HAct returns the base ranking bit for bit |
| Fixed list of allowed inputs, tests with deliberate faults | the evaluation doctrine | 24 tests, 12 deliberate faults all caught |

## Kept for later steps

| item | why not now |
|---|---|
| Training on the model's own driving states (largest T1-kin gain: 6 s error -1.26 / -1.19 m) | needs camera frames from other paths; comes with the simulation step |
| Distance rule as a shield on the plan (removes about 60 % of the unsafe steps with label input; a planner with the trained gap head removed 63 and 75 %) | it would hide whether the world model itself helps; add after the test |
| Encoder tuned on distance (reads the gap at 30 to 60 m on three of three seeds) | rows 256 and 288: it neither helped nor cost driving in v8F. Second arm once the scorer works |
| Averaging two members' weights (0.74 of the ensemble gain) | free gain at the end |
| A quarter of the clips showed no measured cost (+0.11 m [-0.15, +0.38], open) | used to make the first test cheap |

## Not carried over

| paper statement | why |
|---|---|
| "The imagined gap answers our own action with the wrong sign" and the small consistency weight that fixes it | row 280: the reader mixed up the gap with our own speed. The sign is not evidence of a wrong imagination, and at the readable doses the term removed the correct speed response. In HAct the answer per plan is supervised directly, where it can be computed exactly |
| Hierarchy ahead "on all windows, both intervals excluding zero" | row 287: with one shared draw of clips only the critical scenes stay separated |
| Rule inside the training target, own-plan penalty, level term, future-token target, 1 s replanning, choosing clips by criticality | each read flat or costly in the paper |

## The most important lesson

In every v8F arm the plan came from the S, T and O heads. The world model was a training loss with weight 0.1 and **was never read while driving** (row 286). The same row looked for planner errors that its states could explain: none on speed (a share under about 10 % would be missed), and at most 1 to 3 % on lateral errors. The paper also reports that planning on the imagined gap cut the unsafe rate (-0.035 [-0.058, -0.015]) but was no better than extrapolating the lead.

So v8F has not shown that imagination improves driving, and it has not tested it end to end. HAct is that test: the imagined future decides the ranking, and it is trained on what each plan really leads to. The control without imagination sees the same two frames and can extrapolate motion, so it is the fair opponent the paper calls for.

## Owed in the paper

Versions r254 and 12 both still carry the "all windows" and the "wrong sign" statements. Both need the re-read of rows 280 and 287 before they are quoted.
