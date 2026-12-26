# The plan-grid fix: the R10-RL family rows were read on the wrong time grid (`D-R10RL-PLANGRID-1`, MM 4a3d05, 2026-12-23)

**What was wrong.** `r10rl_probe.py` writes the pick's plan (`feat_plan`) as the model emits it: 8 knots at 0.5, 1, 1.5, 2, 3, 4, 5, 6 s (`ddv2_refcv10.KNOT_T`). `r10rl_read.families` and the ported cells of
`r10rl_families.py` are defined on 8 poses at 0.5 .. 4.0 s and read the knots as if they were those poses. So the plan's 6 s point was compared with the human's 4 s point, and speeds after 2 s came out doubled.
Both stage-2 reads (2026-12-21 `nt-r10rl-s0`, 2026-12-23 `nt-r10rl-veto-s0`) quote family rows from it. Not affected: PDMS and every sub-score, the fan rows, the five clauses, both outcomes, the training reward,
the in-run probes (all come from the labeller, which uses KNOT_T), and the navtest reads (the bridge converts the knots before scoring).

**How it was found.** Preparing the navtest families, the seam's `poses` and `knots` differed by up to 31 m. The two columns are the same plan at different times.

**Evidence (all MEASURED on Thor, CPU, 2026-12-23; `famfix.py`, `famfix_veto.json`, `famfix_s0.json`, `famtab_*.txt`).**

* Control A: the new knots -> 0.5 s conversion reproduces the scorer's own poses on 2 x 12,146 navtest plans to 1.9e-6 m.
* Control B: without the conversion the stored rows of both `read.json` files come back exactly (827 of 827 values in each of the 8 cells). So the time grid is the only difference between old and new.
* Same dumps, same estimator (paired log-cluster bootstrap, B 2000, seed 0). No GPU.

**What changes.** For the veto arm: target speed, cross-track, heading, yaw rate and lateral decision are **not separated** (they had read better in nearly every cell); the goal end-point error is separated **worse** on the
sample set (-0.039 m and -0.047 m; it had read 1.1 m better); curvature is separated worse in 2 cells (had been 3); turn-command adherence is not separated (had been worse in 1); distance keeping stays larger in every cell
but by about 0.3 m headway and 0.08 s time gap (had read 0.84 to 0.91 m and 0.22 to 0.24 s). For s0: target speed worse on the sample, yaw rate and curvature worse in all four cells, heading worse in two, the goal end point worse
in all four, turn-command adherence worse on hold seed 1; distance keeping +0.49 to +0.55 m. Both arms shorten the plan: A1X-C drives 1.033 times the human's 4 s path length, the veto arm 0.99 to 1.00, s0 0.96 to 0.98.

**The fix.** `tanitad/eval/r10rl_families.py`: `KNOT_T`, `spline_operator` (the bridge's not-a-knot spline as a linear map, no scipy) and `half_second_plans`; `r10rl_read.families` calls it once on both arms before any cell.
A dump can name its grid in `plan_times_s`; an unknown grid is refused. The old tests could not see the defect because their synthetic plans were built on the reader's own wrong grid; they now say `plan_times_s`, and two new
tests feed a dump exactly as the probe writes it (a plan equal to the human must read zero error). Both are RED on the reader of 01ea14c6. Test record: `fixtests.txt`.
