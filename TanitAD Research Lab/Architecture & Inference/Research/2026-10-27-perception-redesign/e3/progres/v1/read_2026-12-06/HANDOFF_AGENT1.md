# HANDOFF - V1 dev-box CPU steps (2026-12-06, session 4a3ad0c5 sub-agent)

## State
* Pull DONE, md5-verified against Thor (1,735 files, 0 mismatch): `pull/V1/{eval139,train300,train300_sha12.json}`, `pull/E3_R9_pf/dump_s{0,1}`, `pull/floor_dump/{s0,s1}` (floor dump pulled per runbook; V1's score does not read it, S2 comparisons are arm-vs-TS-S). Thor md5 list: `thor_md5.txt` (one stray ssh error line in it, ignore). S6 dumps used in place from `C:/Users/Admin/e3read_work/pull/E3_R9_pf/s6_s{0,1}`.
* Code: `tree/` = `git archive FETCH_HEAD stack` (mirror tip 5b15672d) + refcv8 stage-code dir (`tree/FlyWheels/...refcv8-ship-r8-h2cn-factored`, needed by `fit`; the runbook omits it). DEV_HOLD_SPLIT.json exported from the same tip (sha256 ca5af0203320aba4...; matches the register).
* `rows` DONE rc 0 (`out/rows.log`): train 10,481 windows (8,098 fit rows, 300 clips), eval 4,754 windows (3,668 with GT at all 8 knots).
* `fit` RUNNING detached (`out/fit.log`; TS-D 215 s, TS-S 293 s cumulative; done-marker `out/fit.done`).
* `rest_run.sh` RUNNING detached: waits for fit.done, then (each step behind a >= 5.5 GB commit gate) apply -> IC check (`ic_check.py`, writes `out/IC_RESULT.json`) -> score -> rule. It STOPS at the first failure and writes `out/rest.done` (FIT-FAILED / APPLY-FAILED / IC-FAILED / SCORE-FAILED / RULE-rc=N). On IC-FAILED do not "fix" the reader: report the mismatch in `out/ic.log`, `out/IC_RESULT.json`.
* V0 go flags are passed as PASS/PASS (AMENDMENT 1: "V0-go-W1 PASS and V0-go-W5 PASS at both seeds").

## Check
`cat out/fit.done out/rest.done; tail out/*.log; cat out/V1_EVIDENCE.json out/rule.log`
If `rest_run.sh` died (reboot): re-run `bash C:/Users/Admin/v1_read/rest_run.sh` (fit.done must exist; if fit died, re-run `bash fit_run.sh`).
`env.sh` holds PY / K / P / O.

## Cleanup owed
Delete `tree/` (re-creatable) after the read. Keep `pull/` and `out/` until the MM lands. Deleted so far: `pull/x` (109 MB accidental copy of pull/ made by `ln -s` on git-bash; my own).

## Draft GOALS_AND_CLAIMS row (NOT inserted)
Fill after the rule runs: **H-R9-PR-V1** - rung V1 of the sealed PREREG_R9_PROGRESS_RESIDUAL: rule verdict <V1-G/M/N/...> from `out/V1_EVIDENCE.json`. Evidence class: MEASURED (ours, artifact `out/V1_EVIDENCE.json`, `out/rule.log`). Tier: T0 (teacher-forced / identity-camera roll of E3-final over eval139, os-only dumps; W1 FD/MD on S6 and ade_m on S2 are dump-level diagnostics, NOT T1 driving). Estimators: episode-cluster paired bootstrap per the sealed readers (`r9_e3_w12`, `r9e3_readers`); O2 R^2 = h2n_fit 5-fold CV (train300 rows). Single-seed fits (fit seed 0); the two eval seeds are inference seeds, so a separated CI answers the episode-draw question only (H-ESTIM-SEED-1).
