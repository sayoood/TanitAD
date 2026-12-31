# PREREG R10-SCR-SELFIX: a zero-training fix of R10-SCR's inference selector (MM 4a3d05, 2026-12-10)

Status: **SEALED by the MM, 2026-12-10, before any data of this read exists and before its kit is built.** No roll with either rank mode below has run.
The sha256 of this file as landed is recorded in GOALS_AND_CLAIMS `D-R10SCR-SELFIX-PREREG-1`. Amendments are allowed only before data, each logged
below with its reason; the outcome rows, threshold and comparator are not amendable.

## 1. Why this read exists (the named next arm of a sealed card)
`PREREG_R10SCR_ATTR.md` read **SELECTOR-DOMINANT** (GOALS `D-R10SCR-ATTR-READ-1`, verdict
`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-10-r10scr-attr/results/read/R10_R10SCR_ATTR_VERDICT.json`, MEASURED): the R10-SCR checkpoint ranked by
A1X-C's `blended` key reads PDMS 84.11 / 84.08, by its trained per-term PDM heads 81.89 / 81.86 (R = +2.221). Its sealed next arm: *fix the selector
with ZERO training first, an EP calibration of the rank key, pre-registered before it is run.* The same read shows WHY the heads lose: their choices are
safer (blended minus heads: NC -0.93 / -0.86, TTC -2.08 / -1.86 points, separated) but slower (EP +7.71 / +7.65 for blended; mean selected path 17.40 m
vs 20.13 m; under-1 m plans 4.7 % vs 1.4 %). So the heads carry a real safety signal that their aggregate over-weights against progress. Both arms below
keep that signal and restore progress, each with **no free parameter tuned on any data**.

## 2. Setting (identical to the attribution read except the rank key)
Checkpoint `nt-r10scr-s0` EMA step **21,837** (the banked one), navtest 12,146 tokens, NAVSIM v1.1 PDMS, non-reactive open loop, B_POD, the attribution
kit's tree and bridge, inference seeds 0 and 1. Training is untouched in every mode (training always ranks by `blended`). The switch is the existing
env var `TANITAD_R10_EVAL_RANK` (`stack/tanitad/refs/refcv10_scorer.py`), extended by two values; any other value still RAISES; default stays `heads`.

| arm | `TANITAD_R10_EVAL_RANK` | rank key at eval (survivor masking by `e9_rank` unchanged, applied after) |
|---|---|---|
| **G** (safety veto) | `veto` | `blended`, with every candidate whose heads predict sigmoid(NC) < 0.5 OR sigmoid(DAC) < 0.5 set to -inf. **Fallback:** if no candidate survives BOTH the veto and `e9_rank`'s own survivor mask, the row ranks by `blended` unvetoed (never an all -inf row). 0.5 is the BCE decision boundary, fixed here, not tuned. |
| **P** (geometric EP) | `ep_geom` | the heads' aggregate `log(NC*DAC*(5 TTC + 5 EP_geom + 2 C)/12 + 1e-6)` with the EP head's sigmoid REPLACED by `EP_geom(c) = L(c) / max_c' L(c')`: L = the candidate's own path length (sum of segment lengths from the origin over its 8 poses), max over the scene's full fan. If the max is below the banked NAVSIM scorer's progress threshold (`progress_distance_threshold`, read from the pod's navsim source and quoted file:line in the kit), EP_geom = 1 for the whole row (NAVSIM's own convention). No other change. |

Admissibility (CLAUDE.md, vision-only / goal rules): both keys use only the model's own outputs at inference (its candidate fan and its PDM heads); no
label, no ego future, no privileged channel. ⚠ Beside (PI question Q8, open): the heads read the decoder's candidate queries, into which the tactical
decoder's self-attention mixes the situation queries (`refcv6_tactical.py:404`). That is true of every arm including A1X-C and is not changed here.

## 3. Quantity, estimator, outcomes (committed before data)
Comparator: **attr** = the same checkpoint ranked by `blended` (banked: 84.1148 / 84.0838). Same weights, so a selector effect is read without
training-seed variance; the inference seed is varied (2 seeds) and F_inf = 0.0709 (A1X-C's two reads) is the inference floor.
For each arm X: **D_X(s) = PDMS(X, seed s) - PDMS(attr, seed s), x100, paired on the 12,146 tokens**, paired episode-cluster bootstrap at log_name
(136) and nuplan_drive (44) level, `taniteval/ci.py`, n_boot as the attribution read.

| outcome (per arm) | rule |
|---|---|
| **PASS** | mean over seeds of D_X >= **+0.15** (about 2 x F_inf) AND D_X separated above 0 at BOTH log and drive level at BOTH seeds |
| **ADVERSE** | D_X separated below 0 at log level at both seeds |
| **NULL** | otherwise |

Read-level outcome and named next arm:
* **SELFIX-PASS** (at least one arm PASS): the selector fix is proven on fixed weights. The winner is the PASS arm with the larger mean D (the other
  reported beside). Next: (a) a PI decision on admitting the scorer heads + the winning rank mode into the S3 arms (an architecture change, so the PI's);
  (b) any claim against A1X-C (a different run) waits on a training-seed replicate (H-ESTIM-SEED-1).
* **SELFIX-NONE** (no arm PASS): a fixed calibration does not rescue the heads' aggregate. Next: the training-side fix, a listwise / pairwise ranking
  loss for the heads in place of the pointwise BCE (a training arm: needs a PI go), or the heads stay out of S3.

Reported beside, deciding nothing: D_X per PDM sub-score (NC, DAC, TTC, EP, C); each arm minus A1X-C (two runs, one seed each: read against
H-ESTIM-SEED-1); the four metric families (longitudinal, lateral, tactical; STRATEGIC has no prediction, the layer is off in refc) as arm minus attr,
per seed, paired; selected-plan length; for G the veto rate and the fallback rate; for P the fraction of rows at the EP_geom = 1 floor; **every
separated-worse row** (CLAUDE.md), slices included.

## 4. Controls (must pass or NO verdict is quotable; a control not supplied is a failure)
All of the attribution read's controls carried over per arm: K6 self-pair exactly 0 [0, 0] and the shuffled pairing widens; K0-POD backend identity;
scorer count guards on every score set; attr re-read check (the banked attr seam is the comparator; its scores equal its banked verdict within 5e-4 per
seed); EQ-A1XC on the patched tree in BOTH new modes (A1X-C has no heads, so every mode is the identity on it; plans to 1e-4 m on SMOKE20).
Per mode, new: (1) **reach on the BUILT model in eval**: on a seeded batch of the model's fan size where the mode's key and `blended` disagree on at
least one row, the chosen index equals argmax of the mode's key (masked as `e9_rank` masks); (2) **switch_reached_the_roll**: the arm's seam differs
from the attr seam (max |pose diff| > 1e-3) on at least one token at each seed; (3) G only: the fallback fires on a constructed all-vetoed row and
the result equals `blended`'s argmax; (4) P only: EP_geom equals path length / fan max on a hand-computed fan, and the floor case returns 1.
Deliberate-regression arms in the kit tests: deleting the veto line, or restoring the EP head in `ep_geom`, must turn the matching reach test RED.

## 5. What this read cannot say (stated before the data)
* It does not say the R10-SCR TRAINING lever helps: the attribution read found the decoder change unmeasurable. A PASS is an inference-selector result
  on one checkpoint.
* It does not compare against A1X-C as a decision (two runs, one seed each).
* G's 0.5 and P's normaliser are fixed by convention, not tuned; a NULL here does not rule out a tuned calibration, which would need its own card and
  a held-out split that is not navtest.

## 6. Cost and the go
ESTIMATED ~4 h of the shared pod GPU (RTX A5000): the attribution read MEASURED 1 h 58 min from GPU start to scored for 2 seeds incl. SMOKE20
(`pod_r10_attr_nt.out`: start 19:27:05Z, done 21:25:30Z), times 2 arms, plus EQ per mode. Inference only, no training, no download. ⛔ Needs the PI's go
for the pod GPU before it runs. The kit is built and CPU-tested first (zero GPU).

## Amendments
(none)
