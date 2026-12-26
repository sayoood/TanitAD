# A1X-C Thor G-SUITE kit (commit C = 3b9e696492ac56c77415b8cf6dcf9fedd058b557)

Status: PREP. Nothing written on Thor, nothing run. Thor was read with ls/cat/md5sum/du/df/kill -0 only. The dev-box DRY run passed (`dry_run.log`).

## The command (dev box, after the E3 read has ended)
```
bash E:/Projects/TanitAD-artifacts/mm/a1x_thor_suite/a1x_thor_suite.sh --dry-run   # re-check first (reads Thor only)
bash E:/Projects/TanitAD-artifacts/mm/a1x_thor_suite/a1x_thor_suite.sh             # ship + start, detached
```
Result: `/home/nvidia/r8ns/nt/suite_3b9e696492ac/suite_bound.json`, then `a1x_chain.sh --suite-verdict <that file>`.
Poll with a script, not model turns: `ssh tanitad-thor-wifi 'tail -3 /home/nvidia/r8ns/nt/suite_3b9e696492ac/steps.log'`. Done = `ZZA1XSUITE-DONE-PASSZZ`.
The launcher REFUSES if: E3 read pid 104607 is alive; the suite folder exists; the plan is not exactly commit C; Thor runner md5 differs from C's blob; Thor `/` has < 8 GB.

## Decisions, from source
| decision | value | source |
|---|---|---|
| TIP (baseline) | **dad105ba20ec** = C's parent | `stack/ops/gate/make_thor_suite_plan.py:12-13` ("TIP = the launch commit's parent... keeps the overlay small") and `stack/ops/gate/README.md` Recipe (`--tip <parent>`). A1 did the same: `plan_thor.json` tip 7205d4a6 is the parent of cand 009d1cba (`git diff` between them = 2 files). C^..C touches 1 file under stack/taniteval. |
| overlay | `stack/tests/test_refc_v3_agent_provenance.py` only (CAND's version of every differing file; computed, not chosen) | `make_thor_suite_plan.py:90-110`. A1 overlaid `test_v8f_lora.py` + `_ar2.py` because its launch commit 009d1cba was exactly the commit that fixed those two tests (its message). C's message (3b9e6964): "clear the two tip failures", the fix is the one test file above. The builder REFUSES a deletion; C has none. |
| runner | one process, TIP and CAND as two concurrent stage threads | `thor_gate_runner2.py` main(): one thread per stage. A1 and every E3 suite did this (TIP/CAND `started` equal). Not "TIP then CAND". |
| runner version | the one of C's own tree (md5 287a6a7c, has `THOR_GATE_WORKERS`); identical to Thor's `nt/launch_tree_3b9e696492ac` copy (checked by the launcher) | commit ff0c1f8b message; `r9gate3_chain.sh:50`. A1 used the older serial runner (md5 4ef75118). |
| workers | **3** per stage (6 pytest processes, nice 19, CUDA hidden, OMP 4) | ff0c1f8b ("the study's worker count (e3: 3)"); `r9gate3_study.sh:48` `R9_GATE_WORKERS=3`. E3 suites at N=3 ended in about 37 min wall with PASS. Override: `A1XS_WORKERS`. |
| scope | every `stack/tests/test_*.py` of the commit (826) + the 7 pinned taniteval files | `TANITEVAL_PROTOCOL`; `README.md` "Scope is the pinned protocol". |
| verdict | `gate_verdict.py <G>/v` with `v/res/results -> ../results` | `stack/ops/gate/README.md` Recipe. |
| bind | `cd CAND && PYTHONPATH=CAND/stack python stack/scripts/launch_gate.py suite-bind --verdict v/verdict.json --cand-tree CAND --commit C --out suite_bound.json`; prints `ZZSUITE-BOUND-3b9e696492acZZ` | `launch_gate.py:10577-10584` (`cmd_suite_bind`), `r9gate3_chain.sh:75`. |
| precheck | `python a1x_gsuite_precheck.py <launch_tree> suite_bound.json C refcv8-nt-x4c` (repo blob `...2026-10-26-refcv9-mapft/kit/mapft_gsuite_precheck.py`, takes the profile as an argument; A1's copy hard-coded `refcv8`) | `r9gate3_chain.sh:77`; last line `G-SUITE PRECHECK: PASS`. |
| PASS | (1) `results/ALLDONE` and both `TIP.json`, `CAND.json` `"done": true`; (2) `verdict.out` "regressions: 0, new_fail: 0, rc_without_junit: 0" (A1: PASS); (3) bind marker + file; (4) precheck last line `PASS`, `outside_pinned 0`, launch tree sha == bound cand tree sha (A1: `1826a162fef4c6f2` both). The authority is the gate's own `judge_suite_verdict` (precheck), not the verdict line. | `a1x_thor_suite_run.sh`; A1 `precheck.out`. |

Markers on Thor (`steps.log`): `ZZA1XSUITE-RUNNER-STARTED|RUNNER-OK|VERDICT-OK|BIND-OK|PRECHECK-OK ... DONE-PASS`; any failure prints `ZZA1XSUITE-<STEP>-FAILZZ` and `DONE-FAIL`. Rerunnable: a finished step is not redone.

## Wall time and disk (ESTIMATED)
* A1 (MEASURED, `results/{TIP,CAND}.json` on Thor): 637 files per stage, per-file `s` sum 2952 s each, serial, wall 49 min.
* E3 suites at N=3 (MEASURED, `r9e3/suite_*`): CAND 812 files, `s` sum 6756 s, wall about 37.5 min.
* C: 826+7 files per stage. Estimate **about 40 min wall at N=3**, plus about 1 min each for extract and the three post steps. At N=1 it would be about 2 h (6.9k s serial sum, scaled from E3).
* Disk: `tree_tip.tar` 468 MB; TIP and CAND trees about 470 MB each; junit small. **About 1.5-2 GB peak** (A1's folder: 1.0 GB). Thor `/` had 22 GB free at the dry run. After PASS, `tree_tip.tar`, `TIP/` and `wtmp` can be swept (keep `suite_bound.json`, `v/`, `results/`, `CAND/` — the bound `cand_tree` path points at CAND).
* Scp of 468 MB over Wi-Fi: not measured (UNVERIFIED, minutes).

## UNVERIFIED / needs a decision (read these)
1. **HIGH RISK: the precheck is likely to FAIL on the pin, not on the suite.** `refcv8-nt-x4c` inherits `refcv8-nt` -> `_THOR_ENV_FAILURES` = `launch_gate_thor_env_failures.json`, **168 ids** (`launch_gate.py:434,492`). The mapft pin has **394 ids** (a superset: all 168 plus 226 more), and the 226 are ALL in test files added after A1's commit (MEASURED here, file lists at 009d1cba vs C). The E3 suites on newer commits show 376 Thor failures. Failures on those newer test files will be "OUTSIDE the pinned list" for x4c. Not run here. If so: `suite_bound.json` is still written, `precheck.out` lists the ids (first 20), and the fix is a reviewed pin edit (point the profile at a pin file, with its sha literal) = a new commit, i.e. a different C. MM decision; do not edit the pin from the kit.
2. N=3 on this runner has produced the pinned result on E3 (PASS at 394 pins) but was never compared with N=1 for the 168-pin tests; flaky ids are admitted only if cited in the pin.
3. Precheck uses the launch tree `nt/launch_tree_3b9e696492ac` (the MM's verified 3,590-file tree). If the chain will launch from another tree, set `A1XS_LAUNCH_TREE`; the tree digest must equal the CAND tree's (the dry run proves TIP+overlay == C blob by blob; the launch tree itself was not re-hashed here).
4. `kill -0 104607` assumes the pid is the E3 read driver (it is `r9e3_roll.sh` now). A reused pid would only cause a false refusal.
5. The pytest side folder is `/home/nvidia/refcv8_audit/pyt` (as `r9gate3_chain.sh:51`); presence is checked, its pytest content is not.
6. The A1 `thor_gate_runner2.py` (serial) and the C runner differ only by the workers feature, as far as the ff0c1f8b message says; not diffed line by line.
7. Not run anywhere: `a1x_thor_suite_run.sh`, the real ship, the Thor blob check.

Files: `a1x_thor_suite.sh` (launcher), `a1x_thor_suite_run.sh` (Thor side, shipped), `check_plan.py` (plan == C proof), `dry_run.log`.

## MM update (2026-12-04)
- C moved from 3b9e6964 to **faa9ce4a** (`refcv8-nt-x4c` takes refcv8-mapft's Thor env pin; that was this kit's headline finding). `a1x_thor_suite.sh` now reads `A1XS_COMMIT`, default faa9ce4a. The DRY run at faa9ce4a (`dry_run_faa9ce4a.log`) passes: TIP 820011c2 (C's parent), overlay `stack/scripts/launch_gate.py` only, CHECK_PLAN PASS, and Thor's runner md5 equals the launch tree's. The real run refuses while the E3 read is alive.
- `a1x_ship_thor.sh <C>` (the MM's) ships the tree of C (stack + taniteval) and the four a1x tools to Thor side folders `nt/launch_tree_<c12>` and `nt/a1x_tools_<c12>`, blob-verified with `git hash-object --no-filters`. At faa9ce4a it shipped 3,590 files, Thor count 3,590.
