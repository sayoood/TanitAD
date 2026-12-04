# e3read_s6c_pull_score.sh: dev-box half of the refcv9 E3 final read

## The call (MM wake at AWAIT_OFFTHOR)

```
bash E:/Projects/TanitAD-artifacts/mm/e3read_devbox/e3read_s6c_pull_score.sh        # REAL
bash E:/Projects/TanitAD-artifacts/mm/e3read_devbox/e3read_s6c_pull_score.sh DRY    # guards + export + resume in R9E3_DRY=1, no pull
```
Run it detached (`nohup setsid ... < /dev/null &`) for REAL: pull plus scoring is long. Log: `C:/Users/Admin/e3read_work/logs/s6c.log`,
resume log `logs/s6c_resume.log`, pins `pins.env`, markers `markers/` (`DONE.txt` holds the resume rc; `REFUSED_<mode>.txt` on a refusal).

## Exit codes and markers
| exit | meaning | marker |
|---|---|---|
| 0 / 1 | resume ran; verdict PASS / not PASS | `ZZE3S6C-DONEZZ rc N` |
| 2 / 3 / 4 | resume: judge REFUSED / abort / refused to start | `ZZE3S6C-ABORT-RESUMEZZ` |
| 5 | NOT READY: no `AWAIT_OFFTHOR`, or roll pid still alive. Nothing was touched, re-run later | `ZZE3S6C-ABORT-NOAWAITZZ` / `-ROLLALIVEZZ` |
| 6 | refused or aborted here (NOSSH, ROLLABORTED, STATUS, NOSUMMARY, EXISTS, THORIN, CDISK, DEVPIN, EXPORT, KBASE, SPLIT, THORSHA, PULL, PULLSHA, PULLCOUNT, COMMITLOW, RESUME-DRY) | `ZZE3S6C-ABORT-<why>ZZ` |
| 7 | `E3S6C_TEST_SKIP_AWAIT=1` given in REAL mode | `ZZE3S6C-ABORT-TESTSKIP-IN-REALZZ` |

A half-made pull (`C:/Users/Admin/e3read_work/pull`) is never reused: the next run exits 6 EXISTS; the MM removes it by literal path.

## Guards, in order
1. ssh reachable; `E3_READ/ROLL_ABORTED` absent; `AWAIT_OFFTHOR` present and non-empty; roll pid (default 104607, `E3S6C_ROLL_PID`) not running `r9e3_roll.sh`; last `ROLL_STATUS` line is AWAIT-OFFTHOR; run `summary.json` has done true and final_step 73280.
2. No existing `pull/` (REAL). Every pulled entry exists on Thor. C: free > Thor `du -sm` of the pulled entries + 6 GB (`E3S6C_FLOOR_GB`).
3. Dev-box pin targets exist (baseline dump s6_s0/s6_s1, H2CN plan npz s0/s1, battery code, venv python, registered-sha file).
4. Code export at the read commit, blob-verified (`hash-object --no-filters` against `ls-tree`, every file).
5. K-BASE and split checks (below). REAL only: commit-charge gate (>= 5632 MB free, polls 300 s, 8 h max) before the scoring.

## Pins (all exported by the script; `pins.env` records them)
| pin | value | source |
|---|---|---|
| `R9E3_RD` | `<D>/pull/read` | pulled whole from Thor `E3_READ/read/` (sha256 list + count verified) |
| `R9E3_MS_ROOT` | `<D>/pull/ms` | `ms/E3_{R9,R8}_mapsel/{trace_s0,trace_s1}.npz, rast_s0/, rast_s1/` from Thor `E3_READ/E3_{R9,R8}_mapsel/` |
| `R9E3_R9_S6_ROOT` | `<D>/pull/E3_R9_pf` | `s6_s0`, `s6_s1` from Thor `E3_READ/E3_R9_pf/` (R9 only: the resume reads only the a-dump) |
| `R9E3_RUN_SUMMARY` | `<D>/pull/run/summary.json` | Thor `/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02/summary.json` |
| `R9E3_SPLIT` | `<D>/inputs/DEV_HOLD_SPLIT.json` | copied from Thor `/home/nvidia/r8ns/r9dump/DEV_HOLD_SPLIT.json`; sha256 `ca5af0203320aba4f89e09be81a6bf079d9d4d77708ccb8a3ca2a0ea57e8db0a` == Thor's file == repo `e0/DEV_HOLD_SPLIT.json` at the read commit (MEASURED 2026-12-04) |
| `R9E3_TREE` | `<D>/code_10f780de90ba` | `git archive` of stack/ taniteval/ + the two FlyWheels code dirs at `10f780de90ba...` from the mirror `C:/Users/Admin/tanitad-push` (3,611 files blob-verified in the test) |
| `R9E3_MAPSEL_CODE` | `<R9E3_TREE>/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-25-refcv9-mapsel/code` | same export; the E2 drivers use this same dir for R9E2_MAPSEL_CODE |
| `R9E3_L2_CODE` (optional) | `<R9E3_TREE>/.../2026-10-25-refcv9-l2/code` | same export; set as in the E2 drivers |
| `R9E3_KBASE_REG` | `<D>/kbase/REGISTERED_PF_TABLE.sha256` | git blob `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-20-refcv8-perframe-final/raw/retime_trainfit_pf/FROZEN_GAINS_RETIME_train_pf.sha256` at the read commit (same content as the qland hold copy named in E3READ_TRACE row kbase); content 2aacc9ff32d3... |
| `R9E3_KBASE_BANKED` | `<D>/kbase/BANKED.json` | git blob `FlyWheels/.../2026-10-20-refcv8-perframe-final/raw/retime_trainfit_pf/FROZEN_GAINS_RETIME_train_pf.json` at the read commit; its sha256 is asserted == the registered sha |
| `R9E3_KBASE_REDERIVED` (optional) | `<D>/kbase/REDERIVED.json` | git blob `e3/refcv8_hold/kbase/FROZEN_GAINS_RETIME_train_pf.REDERIVED.json` (sha 6f8c5a70...), asserted == Thor `e3read_inputs/REDERIVED.json`. Set, so K-BASE is not OPEN |
| `R9E3_W12_B_DUMP_ROOT` | `C:/Users/Admin/refcv8_eval_archive/battery/step48852ema_pf` | given by the MM |
| `R9E3_W12_B_PLAN_DIR` | `C:/Users/Admin/w12b_tip/FlyWheels/.../2026-10-26-refcv8-ship-r8-h2cn-factored/out/arms/h2cn/H2CN_DEPLOY8` | given by the MM |
| `R9E3_BATTERY_CODE` | `C:/Users/Admin/w12b_tip/FlyWheels/.../2026-10-15-refcv8-milestone-battery/code` | given by the MM |
| `R9E3_PY` | `C:/Users/Admin/venvs/tanitad/Scripts/python.exe` | given by the MM |

`<D>` = `C:/Users/Admin/e3read_work` (override `E3S6C_D`). The work dir is on C:, never F:.

## Expected disk use
Thor `du -sm` of: `read/` + `E3_R9_pf/s6_s{0,1}` + `E3_{R9,R8}_mapsel/{trace,rast}_s{0,1}` + summary.json (the script prints the exact sum in the log line `disk:`), plus about 0.45 GB for the code export,
plus whatever the scoring writes under `pull/read/`. The script refuses unless C: keeps 6 GB after the pull. At the DRY test C: had 41 GB free. Thor-side sizes were NOT known yet (E3_R9_mapsel etc. do not exist until the roll reaches them).

## Test mode (documented, DRY only)
`E3S6C_TEST_SKIP_AWAIT=1 bash e3read_s6c_pull_score.sh DRY` skips ONLY the AWAIT_OFFTHOR / roll-pid / ROLL_STATUS checks and downgrades "entry not on Thor yet" to a WARN. REAL mode exits 7 on that variable.

## How DRY handles the missing pull dirs
`r9e3_s6c_resume.sh` with `R9E3_DRY=1` only checks that the 11 required pins are non-empty and prints each command; it never touches the filesystem, so nothing is pre-created.

## Caveats (UNVERIFIED)
- The REAL pull and the python scoring have not been run (the Thor outputs do not exist yet). Pull sizes and timing are unknown.
- `r9e3_s6c_resume.sh:43` sets `CUDA_VISIBLE_DEVICES=` (empty). Windows drops an empty variable, so the GPU stays visible to its python. CHECKED by the MM 2026-12-04: none of the off-Thor scorers it calls (`s6c_hold3.py`, `r9e3_compliance.py`, `r9_e3_w12.py`, `r9e3_kbase.py`) contains `cuda`, `device` or `import torch` at 10f780de (grep, 0 hits each), so the scoring cannot use the GPU. It stays a latent defect: set it to `-1` the next time the resume script is edited.
- The roll pid is 104607 as given by the MM; the check also requires its command line to contain `r9e3_roll.sh`, so a reused pid does not block.

## MM review (2026-12-04)
- The registered K-BASE sha is now read as a git blob at the read commit (`.../2026-10-20-refcv8-perframe-final/raw/retime_trainfit_pf/FROZEN_GAINS_RETIME_train_pf.sha256`), not from the qland hold directory, which is not in git. Both hold the same 64 hex, `2aacc9ff32d3...`.
- DRY re-run after the change: rc 0, ZZE3S6C-DRY-OKZZ, 3,611 code files blob-verified, registered == banked (`dry_test_regblob.log`).
- Mutation: pointing the registered path at a non-sha blob (the provenance json) makes DRY abort with rc 6, `ZZE3S6C-ABORT-KBASEZZ`. The check reads the blob it names.
