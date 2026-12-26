# HANDOFF: VAGT-TRK B-stage build (CPU), 2026-11-29 ~17:40 local

## State
All five deliverables are written and tested as far as the report says (`vagt/BUILD_REPORT.md`). One job is still RUNNING, detached via WMI (cmd pid 23336, started ~17:36):
`vagt/build/run_gate_sweep.cmd` runs `tests/test_vagt_gate.py --only <section>` for base, hyg, dvb, live, eval, ckpt, suite, refusals, trainer, then pytest of `test_agent_head.py` and `test_vagt_checker_geo.py`.
Progress: `vagt/logs/GATE_SWEEP_STATE.txt` (one `section rc=N` line each), logs `vagt/logs/gate_<section>.log`, end marker `vagt/logs/GATE_SWEEP_DONE`. Estimated 30-60 min (box is busy; ~30-60 s per trainer subprocess, ~28 subprocesses).

## Exact next step (fresh agent, Sonnet, <= 150k context)
1. Wait for `vagt/logs/GATE_SWEEP_DONE`. Then `grep -h "^FAIL\|SUMMARY" vagt/logs/gate_*.log`. A section passes when its SUMMARY says `0 failed`. Any `FAIL` line is a gate defect to fix in `vagt/build/vagt_gate.py` or `vagt_train.py` (the arm named in the line did not make its check FAIL, or the unmutated base did not PASS). Fix, rerun only that section: `cd vagt/build/tests; CUDA_VISIBLE_DEVICES=-1 C:/Users/Admin/venvs/tanitad/Scripts/python.exe test_vagt_gate.py --only <section> --scratch E:/Projects/TanitAD-artifacts/vagt/tmp/gfx_<section>`.
2. Put the exact pass counts into `BUILD_REPORT.md` section 3 (replace the PENDING line).
3. Delete scratch (below) once DONE exists and nothing runs.

## Open items for the MM (not mine to decide)
* LAND: `vagt/build/*.py`, `vagt/build/tests/*`, `vagt/build/patches/launch_gate_vagt.diff` (a diff against the tip's `refe/launch_gate.py`; it is registration only and the profiles are `mintable: False` until a VAGT card exists), then re-run the pinned launch_gate suite (a pin edit moves profile fingerprints; the diff only ADDS profiles).
* HC40 calibration has labels for only 13 of 40 logs (1,046 tokens): build the other 27 from the HC40 pickles' gt_boxes before setting tau.
* Real smoke needs C1 + frames (forbidden paths for me): command template in `build/run_smoke.sh` (swap the tiny fixture for `--vagt-ckpt F:/safehead_cache/ckpt/C1/model_final.pt`, drop `--vagt-smoke-synth-frames`, run under `driverl-eval` for cv2).
* Checker control residuals (NC 376/384, TTC 344/384 for variant d) are undiagnosed: label feed holds fewer t0 agents than the cache in 3 of 6 tokens.

## Scratch to delete when DONE (all created by this build; sizes at 17:36)
* `E:/Projects/TanitAD-artifacts/vagt/tip/` (~600 MB: remote-tip export, re-creatable with `git archive`; needed by the tests until DONE)
* `E:/Projects/TanitAD-artifacts/vagt/tmp/` (gfx_* fixture dirs, small)
Already deleted at the end of this build: `vagt/tmp/refe_copy` (268 MB), `tmp/eval` (27 MB), `tmp/s0`, `tmp/s8` (32 MB each; summaries kept in `vagt/smoke/`), `tmp/fx` (40 MB), `tmp/launch_gate.orig.py`, 6 small logs (copied into `vagt/logs/` where useful).
