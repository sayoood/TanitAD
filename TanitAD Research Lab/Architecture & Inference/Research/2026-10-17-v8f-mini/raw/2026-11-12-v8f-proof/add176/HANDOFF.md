# HANDOFF ADD176 build (written 2026-12-06 ~01:05Z by the build agent; card sha256 61398d31..., unedited)

## State
* Built and tested: 34 tests pass on the dev box (CPU) and on the pod (CPU), `tests/test_add176.py`. Each control has a red arm (c1, c1b, c2, c5, argv identity, true-size final batch, delete-path guard).
* NOT launched: the full GPU stage, c1b, INT training. Nothing staged, committed or pushed.
* **The measuring smoke is RUNNING on the pod** (launched 00:54:44Z, detached, `nice 10`): `/workspace/v8proof/add176/code/add176_smoke.py`, log `add176/logs/smoke.log`, `smoke/smoke.out`. Phases: stage 100 clips (done, 108 s, 12.48 MB/s) -> production frame build (CPU, 2 workers, about 1 h) -> E0 re-encode + c1 (GPU, flock) -> E1_s0 re-encode, INT clips written (GPU, flock) -> delete block -> hybrid INT cache + c5 -> 50 steps of INT_s0 (GPU, flock; non-fatal if it fails).
* GPU is taken per step inside the script by `fcntl.flock` on `/workspace/locks/gpu.lock` (not by an outer `flock` wrapper, so the CPU phases do not hold the GPU); it waits while PRIORITY_refcv9 exists and while nvidia-smi shows a compute app; planned and realised GPU lines are appended to `/workspace/SHARING.md`. Stop: `touch /workspace/v8proof/add176/STOP`.
* Markers: `/workspace/v8proof/add176/smoke/SMOKE_DONE.txt` or `SMOKE_STOP.txt`; result `smoke/SMOKE_RESULT.json`; per-block record `done/smoke/block_0000.done`; first failure `done/smoke/STOP.txt`.

## Exact next step
1. `bash F:/TanitAD-scratch/v8proof/add176/watch_smoke.sh` (one line: `EVENT SMOKE_DONE` | `EVENT SMOKE_STOP` | `DEAD`; polls every 5 min).
2. On SMOKE_DONE: `bash F:/TanitAD-scratch/v8proof/pod/pssh.sh "cat /workspace/v8proof/add176/smoke/SMOKE_RESULT.json" > F:/TanitAD-scratch/v8proof/add176/SMOKE_RESULT.json`, then `python F:/TanitAD-scratch/v8proof/add176/add176_project.py SMOKE_RESULT.json --md` (add `--train-s-per-step X` from the log tail of `train50`). That table goes to the PI.
3. Read `c1` first: if `PASS` is false the card STOPS before the GPU stage and the PI decides on a CTLr arm (card section 6). FACTS (c) says exact equality is not expected (cross-device for both sources).
4. On SMOKE_STOP: read `done/smoke/STOP.txt` and `logs/smoke*.log`; delete `smoke/SMOKE_STOP.txt` and `done/smoke/STOP.txt`, relaunch the same command (finished blocks are skipped): `cd /workspace/v8proof/add176 && PYTHONPATH=pylibs nohup setsid nice -n 10 /workspace/v8proof/venv/bin/python code/add176_smoke.py < /dev/null > smoke/smoke.out 2>&1 &`.
5. Full stage (only on the PI's confirmation of the projection): `add176_run.py --tag full --clips-file <14,512 clips> --steps E1_s0:int --int-cache /workspace/v8proof/add176/cache_int`, then `add176_finish.py`, `add176_c5.py` (all 14,512), `add176_argv.py --b 0|1`, the chain's selfcheck, `add176_gate.mint`. c1b (304 read clips, sha against the banked `reencode4.json`) runs first in that stage: `add176_c1b.py`.

## Findings that change the card's cost picture
* CPU, not GPU, bounds the stage: the production builder takes 65.7 and 69.9 s per clip per worker under the pod's load (load average 15 to 18 on 7.65 cores). At 2 workers that is about 100 clips/h, so 14,512 clips is on the order of 145 h of build wall time (ESTIMATED; the smoke's 100 clips give the measured rate; `add176_project.py` computes it). The card's section 8 table has no CPU line.
* The pod had no torchvision/av/transformers and no DINOv3: installed in `add176/pylibs` and `add176/hf` (own folder; torch untouched). See FACTS.md.
* INT's manifest must differ from cache_union's (md5/bytes/int) for c2 to be able to fail on it; the clip list, order, shapes are identical (asserted).

## Files (dev box `F:/TanitAD-scratch/v8proof/add176/`, mirrored on the pod in `/workspace/v8proof/add176/code/`; sha256 in SHA.txt)
add176_core.py, _gate.py, _stage.py, _build.py, _encode.py, _run.py, _finish.py, _c5.py, _c1b.py, _argv.py, _smoke.py, _project.py, tests/test_add176.py (+ tests/fixtures: the three CTL argv files), pod_fetch_inputs.py, pod_fetch_lora.py, pput.sh, watch_smoke.sh, FACTS.md, HANDOFF.md.
The ADD175 route files are copied UNEDITED to `code/encdist/` (encdist_core, _controls, _clips, _reencode, _reencode4, src/): sha256 equal to `F:/TanitAD-scratch/v8proof/encdist/`.
Pod data (own): `add176/{pylibs,hf,meta,enc,work,res,done,logs,smoke}`; the INT cache will be `add176/cache_int` (about 63 GB, full stage only). Pod disk free at start 252 GB.

## Deletions (own temp, literal paths)
Pod: `/workspace/v8proof/add176/work/pre` 116,647,645 B (logged in `/workspace/v8proof/DELETIONS.log`, re-creatable); `/workspace/v8proof/add176/tmp_pytest` (pytest basetemp, about 1.5 MB each, 3 times, not logged individually). The smoke deletes its block folder `add176/work/smoke/block_0000` itself and logs it there. Dev box: scratchpad `bt176` pytest basetemp (deleted), four probe scripts in `add176/` (deleted).
