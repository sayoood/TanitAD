# READ_DOSE: the T9 read build (H-ST-DOSE-1), CPU, built 2026-12-06

Card: `next_recov/PREREG_DOSE.md` (primary, names, secondary, fresh guard); route read, controls C1-C4 and the beside block are `PREREG_SPEEDDB.md` + AM1, as PREREG_DOSE says. Port of `next_recov/speeddb/` (T8 read, run end to end 2026-12-06) with T9 for T8, nothing else moved except the items listed under "What differs from the speeddb read". No T9 rollout, training, GPU lock, commit or push. T9 checkpoints did not exist at build time. The launch kit is `deepbank/kit9/` (`KIT9_LAUNCH.md`).

## Files (all in `next_recov/dose/`)
| file | does |
|---|---|
| `run_dose.py` / `run_dose.cmd` | detached driver (MM launches, after the T9 chain). Waits (poll 60 s, cap 72 h, by script) for `lever3/runs/T9_s0` and `T9_s1` `ARM_DONE` + `train/ckpt_last.pt`; then argv diff, 4 CPU rollouts (aged first), 2 CPU replays, `dose_engine.py`, `dose_read.py`, then the secondary: `trainfit_t9.py --arms T6,T9` (~35 min CPU), `dose_trainfit_read.py`. r7_gate memory gate as speeddb's. Records `DOSE_SEQ.json`, `DOSE.done`, `run_dose.rc`. |
| `dose_roll.py` | l3_roll unchanged, T9 checkpoints; refuses unless each rollout's argv equals T6's banked argv except ckpt / tag / out paths (`ARGV_DIFF.json`: all_pass True, 4 of 4, MEASURED now). |
| `dose_engine.py` | four families T9 - T6, aged and fresh, STRATEGIC in full (lever-3 engines). One addition: it also keeps the fresh STRATEGIC cells (value and interval), `aged_engine.fresh_strategic_cells`, for the fresh guard. |
| `dose_read.py` | PREREG_DOSE: `D_T9`, names DOSE-LOWERS / DOSE-NO-EFFECT / DOSE-RAISES / UNRESOLVED / BLOCKED, controls C1-C5, route read, beside (REACH / FLOOR, cross-track, beta, families), fresh guard. Writes `RESULT_DOSE.json`; rc 2 = a control failed (BLOCKED). |
| `trainfit_t9.py` | COPY of `next_recov/trainfit/trainfit.py`. `trainfit.py --arms` takes the model checkpoints but hard-codes the arm of the argv (`runs/T8_s<k>/argv.json`) and of the C5 record (`runs/T8_s<k>/selfcheck/c5_t8.json`), so it cannot take T9 without an edit. ONLY those two paths (T8 -> T9), the `--arms` default (T6,T9) and the docstring head differ; `dose_trainfit_read.py` diffs the copy against the original and names BLOCKED on any other change. |
| `dose_trainfit_read.py` | names the secondary read from `trainfit/RESULT_TRAINFIT.json` with PREREG_TRAINFIT's bars at the card's literal E(T6) = 12.48 m: LABEL-LEARNED (upper CI < 0, D_fit <= -3.12 m, both seeds < 0) / LABEL-NOT-LEARNED (whole CI inside +-1.248 m) / UNRESOLVED / BLOCKED. Uses `trainfit_t9.verdict` unchanged. Writes `RESULT_DOSE_TRAINFIT.json` with the recomputed E(T6), whether it reproduces H-ST-TRAINFIT-1's 12.4777 m (within 0.05 m), and the committed meaning. |
| `test_dose.py`, `run_dose_mutants.py` | whole-file CPU tests; 11 mutants of the read port. |

Control side is T6's banked dumps (`deepbank/read/out/t1`) and replay records (`next_recov/replay/REC_T6_s*.npz`); T6 is never re-rolled.

## What differs from the speeddb read (every change, nothing else)
1. Arm T9 for T8 (names, paths, `SP.DUMP_ROOT["T9"]`, `SP.REC["T9"]`, replay records `dose/replay/REC_T9_s<k>.npz`).
2. Names DOSE-* (same bars: |CI| against 1.0 m, D < -F with F = 0.248 m, both per-seed D < 0).
3. **C5** (PREREG_DOSE): every tick 1, 2, 3 replaced > 0 in `c5_t9.json`'s probe AND the training summary's `dagger_label_replaced / dagger_rows >= 0.30` (T8's was 15,229 / 191,664 = 0.079 and is a test case that must FAIL the new bar). A C5 failure makes every name BLOCKED.
4. **Fresh guard** (`res["fresh_guard"]`, printed with the name): every fresh four-family cell of `fresh:T9_minus_T6` with verdict WORSE (interval above 0, both seeds above 0, |D| > the T6 seed-spread floor) with `D`, `interval`, `per_seed`, `F`; cells whose interval excludes 0 with |D| <= F in the worse direction, and cells that were not computable, are listed apart (never dropped); STRATEGIC fresh cells are listed with value and interval when the engine kept them, else the family string (WORSE or MIXED) is listed with "family only". A missing or errored engine reads `NOT-COMPUTABLE`, never a pass. Cells read: LONGITUDINAL (speed_mae_mps, along_mae_m), HEADWAY:U, LATERAL (heading_mae_deg, yaw_rate_mae_degps), TACTICAL (ade_tac_m), STRATEGIC (30 / 50 / 80 m).
5. Secondary read appended to the driver (above).
6. Stated guess before data in `RESULT_DOSE.json`: D_T9 -0.3 to -1.5 m (HYPOTHESIS, PREREG_DOSE).

## Tested (MEASURED, this session; `pytest_run.log`, `MUTANTS_RESULT_DOSE.txt`)
* Whole file `test_dose.py`: **23 passed** (7 s) on a quiet machine. Every name reachable and boundaries; D sign mutant; paired keys; route read recovers planted coefficients; C5 records incl. the 0.30 boundary (1,200 / 4,000 passes, 1,199 fails, T8's 0.079 fails, no `dagger_rows` fails); C4; the fresh guard (green control, WORSE cells listed with value and interval, straddle listed apart, uncomputable listed, STRATEGIC cells, family-only, failed engine = NOT-COMPUTABLE, and on the REAL banked T8 `BESIDE_FAMILIES.json` re-keyed to the T9 pair: 6 cells read, none worse, then a planted WORSE cell is listed with its interval); secondary names (both bars, boundaries, BLOCKED cases, and the banked H-ST-TRAINFIT-1 result reproduces LABEL-NOT-LEARNED with E(T6) 12.4777 m); the trainfit copy differs only in the arm paths (and a mutated copy is caught); driver refuses to start rollouts without both ARM_DONE; the driver runs the secondary after the primary.
* **C1 on T6's real data equals `speeddb/C1_T6.json` EXACTLY** (`C1_T6_dose.json` == `../speeddb/C1_T6.json` as parsed JSON; S_along 5.9007 m, n 2542 / 2508 / 141, speed-cell R2, |S_along(T6_s0) - S_along(T6_s1)| = 0.2481 m).
* C4 on T6 real data (1.34 % <= 2 %), C2 function on T6_s0's checkpoint (strict, 0 missing, 0 unexpected).
* `dose_roll.py --diff`: argv of the 4 T9 rollouts equals T6's banked argv except ckpt / tag / out, all_pass True.
* Mutants: see `MUTANTS_RESULT_DOSE.txt` (summary line and stderr tail per run).
* NOT run (needs T9): rollouts, replays, C2 / C3 / C5 on T9, the engine, the primary read, `trainfit_t9.py` on T9 rows (its code path is trainfit.py's; the copy was not executed here, only imported and diffed).

## Launch (the MM launches; not launched here)
After the T9 chain has written both `ARM_DONE`: `python F:/TanitAD-scratch/rollhist/deepbank/kit7/launch_wmi.py F:\TanitAD-scratch\rollhist\deepbank\next_recov\dose\run_dose.cmd`
Check `DOSE.done` (one line), `run_dose.rc`, `DOSE_SEQ.json`; results `RESULT_DOSE.json` (name, controls, `fresh_guard`) and `RESULT_DOSE_TRAINFIT.json`. Needs no GPU. The driver waits by itself for the arms.

## Disk and cost (ESTIMATED from the T8 read)
Rollout dumps ~118 MB under `dose/out/t1`; replay records 2 x ~4 MB; trainfit work folder + label cache (the trainer's own KINCACHE, regenerated: ~9 min extra, one file per seed) under `dose/trainfit/tmp`; reads ~1 min; trainfit ~35 min. CPU only, memory-gated.

## Limits
* A separated CI answers the episode question only (H-ESTIM-SEED-1); the committed meaning table of PREREG_DOSE is applied by the MM, not by this script.
* The trainfit copy was not run on T9 (no T9 checkpoint). Its E(T6) is recomputed on T6's rows and compared to the banked 12.4777 m; a mismatch is reported in `RESULT_DOSE_TRAINFIT.json`, while the name uses the card's 12.48.
* Fresh v_own = v_cam = the dump field `v0`, as in the speeddb read.
