# HANDOFF -- TTC-veto feasibility (armed 2026-11-29)

State: smoke PASSED (30 tokens: c==table nc 1920/1920, c==table ttc 1920/1920, c2==c 1920/1920; ~3.2 s/token with NC shards running).
`run/wait_then_run.py` (detached via WMI; cmd pid 76196, python child 50420, log `run/waiter.log`) polls `ncveto/full/DONE_{0,1,2}of3`, then launches 3 shards
(`run/run_shard{0,1,2}.cmd`, BelowNormal, hidden, CPU, each waits for commit free >= 6 GB; pids in `run/pids.txt`, logs `run/shard{i}.log`), relaunches a shard that dies
without its DONE file (max 3 tries; parts of 100 tokens are resumable), then runs `ttc_analyse.py` and writes `ANALYSE_DONE` (content rc=N).
Outputs on completion: `TTC_FEASIBILITY.json`, `TTC_RESULTS_AUTO.md`, `run/analyse.log`. Shard DONE files `full/DONE_{i}of3` carry `c_table_mismatch_nc/_ttc` and `c2_ne_c` (all must be 0).
ETA: starts when the NC shards finish; ~4,049 tokens/shard at ~2-3.5 s => ~3-4 h after that.

Read first: the CONTROLS line at the top of TTC_RESULTS_AUTO.md. If it does not say ALL PASS, the numbers are void (control 4 = the MM's oracle numbers reproduced to < 1e-6).

If the waiter died: relaunch it with WMI (see this file's command in run/waiter.log header) or run the three `run/run_shard{i}.cmd` by hand, then
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -W ignore E:/Projects/TanitAD-artifacts/ttcveto/ttc_analyse.py`.

Cleanup (own data only, after the MM lands the deliverables): delete `ttcveto/full/` (npz parts, re-creatable from ttc_dump.py), `ttcveto/smoke/`, `run/*.log`.
Notes: TTC's collided-track list (`temp_collided_track_ids`, pdm_scorer.py:420) is separate from NC's (`proposal_collided_track_ids`, :299); both start from observation.collided_track_ids, which is [] for the cache (built by update_detections_tracks).
