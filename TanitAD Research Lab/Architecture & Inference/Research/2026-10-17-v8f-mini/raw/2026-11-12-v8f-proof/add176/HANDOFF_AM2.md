# HANDOFF ADD176 AM2 (written 2026-12-06 ~11:55Z)
Card `PREREG_V8F_PROOF_ADD176_AM2.md` sha256 268075021f5a4243... (frozen, unedited; copy on pod `/workspace/v8proof/add176/`).

## Built (dev box `F:/TanitAD-scratch/v8proof/add176/`, mirrored to pod `code/`, sha256 equal both sides)
* `add176_encode2.py` 044c7ac0... : same CLI/ledger/result as add176_encode.py; prefetch (2 workers, depth 3) + writer thread; encode call/order unchanged; result adds `wall_s`, `impl`; `--drop-frame CLIP:IDX` = regression hook.
* `add176_full2.py` 27efe712... : new driver (add176_full.py untouched, its helpers imported). Changes: encode2 from block 1; c1r2 preflight; AM2 s4 projection (`rate_inputs`/`project2`); writes `full/AM2_LAUNCH.json`.
* `watch_full2.sh` (same as watch_full.sh, counts `add176_full2.py`).
* `tests/test_add176_am2.py` 9 tests; whole suite 75 pass (66 + 9).

## Launched 2026-12-06T11:53:07Z
Pod driver pid 2013963 (`nice -n 10 setsid`), log `/workspace/v8proof/add176/logs/full.log`, stdout `full/full2.out`. Old STOP set aside as `full/STOP_20261206T114159Z_gpu_budget.txt`. SHARING.md line appended. Start gate: 0.50 h + prior 13.80 h = 14.30 h (old rate not used).

## What c1r2 does (full/c1r2.json when done)
Block 0's frames were deleted, so c1r2 first stages+builds the 100 smoke clips (CPU, work/full/c1r2), then under the flock: E0 and E1_s0 compare-only (mode c1) against cache_ctlr / cache_int block-0 tokens, max abs 0.0 on all 100 (else STOP); then 1 clip with frame 50 dropped on E0, must FAIL (else STOP). Rate for the gate = lock-held seconds of the two identity runs / 100 pairs. Scratch deleted after (logged).
After c1r2 each block does stage -> build -> E0 -> E1_s0 (encode2) -> c5 -> delete as before; gate uses cumulative blocks 1+ rate (state keys enc2_gpu_s, enc2_clips).

## Next
1. `bash F:/TanitAD-scratch/v8proof/add176/watch_full2.sh` (background): EVENT BLOCKS/STOP/DONE/DEAD.
2. On first event read `full/c1r2.json` (verdicts, regression, rate_s_per_pair), `full/STATE.json`, and the log line "GPU gate block_0001". If the projection is still over 18.5 h the AM2 s5 lever is pre-decoding frames outside the lock; thresholds are the PI's.
3. Stop: `touch /workspace/v8proof/add176/STOP`. STOP.txt after a failure: read, set aside, delete STOP, relaunch with the same command (`code/add176_full2.py`).
Deletions: none by this agent on the pod (c1r2 scratch is deleted by the driver and logged in DELETIONS.log). Dev box: pytest basetemp am2 and all deleted, logged in DELETIONS.log.
