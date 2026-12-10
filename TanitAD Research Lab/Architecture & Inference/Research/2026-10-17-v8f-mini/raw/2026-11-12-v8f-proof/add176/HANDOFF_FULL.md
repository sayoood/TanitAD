# HANDOFF ADD176 FULL stage (written 2026-12-06 ~06:55Z by the build agent)
Cards: parent `PREREG_V8F_PROOF_ADD176.md` (61398d31...), `PREREG_V8F_PROOF_ADD176_AM1.md` (1fd65bf9..., CTLr arm; PI "Yes add the ctlr arm"). Both frozen, unedited.

## State
* **Launched 2026-12-06T06:47:40Z**, detached on the pod (`setsid nice -n 10`), driver PID 157397, `/workspace/v8proof/add176/code/add176_full.py`. Plan: 49 blocks (block 0 = 369 clips: the 100 smoke clips + the 269 c1b read clips that are training clips, plus 14 c1b clips that are only built; then 48 blocks of <= 300).
* Per block: stage -> build (4 workers) -> E0 encode (writes `cache_ctlr`) -> E1_s0 encode (writes `cache_int`) -> c5 on both -> delete frames. Block 0 also runs c1r (STOP on fail) and c1b (reported).
* After the last block: finish both manifests, c5 over all 14,512 clips for both caches + same-clip-list/order/n_frames check, 4 argv (CTL_s<b> except --cache-dir/--out), 4 CPU selfchecks, c7, 4 gate tokens (manifest sha256 bound), 8 deliberate regressions (each arm's argv at cache_union and at the other arm's cache must fail on the MANIFEST), then training INT_s0, CTLr_s0, INT_s1, CTLr_s1 under the flock.
* STOP rules in the driver: realised + projected GPU > 18.5 h or > 40 h (start projection 14.13 h); free disk < 40 GB before a block; any c1r or c5 failure. Also stops on stage/build/encode failure, selfcheck/c7/gate failure, operator stop file.
* ESTIMATED wall time 55 to 107 h (CPU-bound, 7.65 cores shared). GPU ~14.2 h in short holds. Plan posted in `/workspace/SHARING.md`.
* A dry selfcheck of INT_s0 on the smoke cache runs in the background at the start (checks the selfcheck + c7 path early); result `full/preflight.json`.

## Paths
* Dev box `F:/TanitAD-scratch/v8proof/add176/`: `add176_full.py` (driver), `add176_core.py`/`_gate.py`/`_argv.py` (extended), `tests/test_add176.py` (66 tests, pass on dev box and pod), `watch_full.sh`, this file.
* Pod `/workspace/v8proof/add176/`: `code/` (mirror), `full/` (markers: STATE.json, heartbeat.txt, STOP.txt, DONE.txt, blocks/*.done, c1r.json, assemble.json, gate.json, argv/, tokens/, FULL_RESULT.json), `logs/full.log`, `logs/full_*.log`, `res/full/` (ledgers, c1b/c1b.json), `cache_int/`, `cache_ctlr/` (~63 GB each at the end), `run/<RUN>/train/` (checkpoints, `RUN_RECORD.json`).
* Stop request: `touch /workspace/v8proof/add176/STOP`. Resume after a STOP: read `full/STOP.txt`, fix, delete `full/STOP.txt` and `STOP`, relaunch: `cd /workspace/v8proof/add176 && PYTHONPATH=pylibs nohup setsid nice -n 10 /workspace/v8proof/venv/bin/python code/add176_full.py < /dev/null > full/full.out 2>&1 &` (finished blocks, phases and runs are skipped; a block whose frames are built skips stage + build).

## Exact next step
1. `bash F:/TanitAD-scratch/v8proof/add176/watch_full.sh` in the background: one line `EVENT BLOCKS n/49` (every 10 blocks) | `EVENT STOP <why>` | `EVENT DONE` | `EVENT DEAD`.
2. On the first milestone read `full/c1r.json`, `full/STATE.json` (c1b, GPU) and report to the PI: c1r result, c1b result (cross-device figure beside c1), realised GPU vs 14.2 h.
3. On DONE: `full/FULL_RESULT.json`; the 4 checkpoints are in `run/<RUN>/train/ckpt_last.pt`. Next: box 2 eval-141 re-encodes of E1_s0 and E0 (same route), then 4 T1-kin rollouts, then the AM1 reads (INT - CTLr per base, floor CTLb - CTL). The caches stay until the checkpoints and eval are banked.
4. On STOP: report `full/STOP.txt` to the coordinator; a failed c1r or c5 is a finding, not a retry.

## Notes
* c1r check form: the smoke kept no E0 token file (c1 mode writes none), so c1r compares each smoke clip's full comparison record against cache_union (rows, max abs, rel-L2, unequal fraction, float64) with the smoke's ledger: equal records to the last digit. It also reports the smoke's INT token files against this run's directly (information).
* c1b needs no token upload: it compares the sha256 of the pod's DEP4 files with box 2's banked hashes; a non-identical result is reported (cross-device), not a STOP. Its DEP4 files are deleted after the hash (logged in `/workspace/v8proof/DELETIONS.log`).
* Deletions so far: pod `/workspace/v8proof/add176/code/tests/tests` (misplaced test copy, logged). Block scratch is deleted by the driver after each block and logged in `DELETIONS.log`. Dev box: pytest basetemp `C:/Users/Admin/AppData/Local/Temp/claude/bt176`.
