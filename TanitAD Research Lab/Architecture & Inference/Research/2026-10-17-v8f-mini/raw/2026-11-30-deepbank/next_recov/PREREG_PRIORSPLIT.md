# PREREG: where is the own speed carried, the frozen prior or O's residual? (H-ST-PRIORSPLIT-1, MM, 2026-12-06)

Written before any prior output is computed on any window. CPU only, zero training, banked checkpoints and dumps.

## Why (MEASURED)
* T6 keeps 94.6 % of its own-vs-logged speed gap through the 2-6 s band: beta **0.946182** (R2 0.645, n 50,160 knot points,
  `statepart4/RESULT_STATEPART4.json` T6_primary.speed_carry), and 5.10 m of the aged along excess is reachable (H-ST-STATEPART-4).
* The plan is `upsample_prior(p30) + res` with `p30 = prior(p10f at tick i, base)`, a FROZEN P10 prior, and `res` a zero-initialised
  residual from O's head (`tree_recov/stack/tanitad/models/v8f_mini.py:990-995`, `:844`). On T1-kin rollouts p10f is the model's own
  history, so the prior extrapolates the model's own speed by construction.
* H-LEVELHEAD-1/2 (2026-11-05): a vision speed level fed to O as a conditioning token read **O-INSENSITIVE** (+3 m/s at the input moved the
  plan's speed by at most 0.016 m/s). speed_v1 labels at p 0.1 (T8) did not move beta (0.9467).
* Open: does O's residual correct the prior's carried speed at all? If not, no label or token that acts through O's conditioning can
  move the along gap, and the target speed has to enter where the speed is set.

## Data and quantities
T6_s0 and T6_s1, the banked aged P30 rollouts (grid_p30, readout K, T1-kin/hb0.2, logged frames), the same windows, own-pose reference,
band (knots 10..29) and validity mask as `statepart4.py` (2,542 aged windows, 34 excluded). For each window, at the readout tick:
* `plan`: the dumped plan (as statepart4 reads it); `prior`: `upsample_prior(p30)` on the same tick and the same inputs, put on the plan's
  knot grid exactly as the dump puts the plan; `res = plan - prior`.
* `beta_plan` = statepart4's `beta()` on the plan; `beta_prior` = the same function with the prior in the plan's place.
* **Primary: `G = beta_prior - beta_plan`**, the share of the own speed gap that O's residual removes. Interval: episode-cluster bootstrap
  over episodes (clip_index), both slopes refit on each resample, B 2000, rng seed 0, 95 % percentile, seeds pooled; per-seed values
  reported. Answers the episode question only (H-ESTIM-SEED-1).

## Names (fixed now; checked in this order, the first that holds is the name)
| name | condition |
|---|---|
| BLOCKED | any control fails |
| PRIOR-NOT-OWN | upper CI of beta_prior < 0.85 (the prior does not carry the own gap; the persistence is O's) |
| PRIOR-BOUND | lower CI of beta_prior >= 0.85 AND upper CI of G < 0.15 (the prior carries the gap; the residual removes under 15 % of it) |
| RESIDUAL-CORRECTS | lower CI of G > 0.15 |
| UNRESOLVED | otherwise |

## Meaning (committed)
| name | next |
|---|---|
| PRIOR-BOUND | the speed is set by the prior from the model's own state and O barely corrects it: a target speed must enter where the speed is set (the prior's speed input, or a residual path whose along gain is driven by a vision target). That is an architecture card for the PI (L2 redesigned); a conditioning token alone is not offered again |
| RESIDUAL-CORRECTS | O does move the speed; the persistence is a learned choice. Next follows D1's name (labels/recipe at O); an L2 token path stays admissible only with an O-sensitivity check built in |
| PRIOR-NOT-OWN | the persistence lives in O's reading of its own state (the ego token): next is a zero-training ego-token sensitivity read on T6 |

## Controls
* C1: `beta_plan` on T6 equals 0.946182076837039 within 1e-9 (the same code path as statepart4).
* C2: the prior and the plan are recomputed on the same inputs, and the recomputed plan reproduces the dumped plan: max |diff| <= 1e-3 m
  over all valid aged windows, computed in the planner's dtype (float32).
* C3: `plan_recomputed - prior - res_recomputed` is 0 within 1e-5 m (the split is exact).
* C4 (zero control): with O's residual coefficients forced to zero, the recomputed plan equals the prior and G reads exactly 0.0.
* C5: window counts equal statepart4's (2,542 aged, 34 excluded).
* Mutant (must go RED): computing `beta_prior` from the plan array must fail C3 or C4's check in the test suite.

## Beside (names nothing)
Per-seed G; the mean residual along contribution at 6 s (m); the same split on T8 and, once its rollouts exist, on T9 (does the dose change
the residual's correction? paired difference vs T6, same estimator).

## Stated guess before data (HYPOTHESIS)
beta_prior 0.97-1.02 and G 0.03-0.08, i.e. PRIOR-BOUND.

## Scope
T1-kin/hb0.2, aged P30, readout K, logged frames, no T2 claim. No training, mint or GPU. Runs after the D1 read's CPU steps (it must not
compete with them for memory).
