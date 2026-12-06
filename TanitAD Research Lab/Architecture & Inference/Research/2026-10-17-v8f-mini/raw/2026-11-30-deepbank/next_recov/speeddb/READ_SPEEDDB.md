# READ_SPEEDDB: the T8 read build (H-ST-SPEEDDB-1), CPU, built 2026-12-06

Card: `next_recov/PREREG_SPEEDDB.md` + `PREREG_SPEEDDB_AM1.md`, implemented as written. No T8 rollout, training, GPU lock, commit or push. T8 checkpoints did not exist at build time.

## Files (all in `next_recov/speeddb/`)
| file | does |
|---|---|
| `run_speeddb.py` / `.cmd` | detached driver. Waits (poll 60 s, cap 72 h) for `lever3/runs/T8_s0` and `T8_s1` `ARM_DONE` + `train/ckpt_last.pt`, then: argv diff, 4 CPU rollouts (aged first), 2 CPU replays, `sd_engine.py`, `speeddb_read.py`. r7_gate memory gate (two readings >= 12.5 GiB 60 s apart; own-tree kill below 1.0 GiB; rollout refuses below 12 GiB). Records `SPEEDDB_SEQ.json`, `SPEEDDB.done`, `run_speeddb.rc`. |
| `sd_roll.py` | l3_roll unchanged; T8 checkpoints; refuses unless argv equals T6's banked argv except ckpt / tag / out paths (`ARGV_DIFF.json`, all 4 pass now). |
| `sd_engine.py` | four families T8 - T6, aged and fresh, STRATEGIC in full (lever-3 engines, junctions onto T6's banked dumps). Beside only. |
| `speeddb_read.py` | the card: D_T8, names, C1-C5, route read, beside (REACH/FLOOR via statepart4 imported, cross-track delta, beta per arm, families). Writes `RESULT_SPEEDDB.json`; rc 2 = control failed (name BLOCKED). |
| `test_speeddb.py` | whole-file CPU tests. |

Control side is T6's banked dumps (`deepbank/read/out/t1`) and replay records (`next_recov/replay/REC_T6_s*.npz`); T6 is never re-rolled. Mild note: the card fixes F = 0.248 m; the read also recomputes |S_along(T6_s0)-S_along(T6_s1)| and records both (names use the card's F).

## Tested (MEASURED, this session, see `pytest_run.log`)
* Whole file `test_speeddb.py`: 16 passed, 0 skipped, 8 s (`pytest_run.log`).
* Names table: every name reachable, boundaries (-1.0 / +1.0 exclusive, D < -F, both per-seed D < 0). D_T8 sign mutant (T6 - T8) reads RAISES, not LOWERS: RED as required.
* Route read recovers planted coefficients (0.03 tolerance, CIs bracket); a mutant swapping v_cam and v_scene lands the coefficient in the wrong slot (caught). It also runs on T6's real aged (2,542 windows) and fresh (4,798) data.
* C1 on T6's real data: S_along 5.9007 m [5.008, 6.863], S_cross, n (2542/2508/141) and speed-cell R2 equal to H-ST-STATEPART-2 EXACTLY (`C1_T6.json`, pass). Recomputed |S_along(T6_s0) - S_along(T6_s1)| = 0.2481 m, matches the card's 0.248.
* C4 on T6: 1.34 % of aged windows unusable (<= 2 %). C2 function on T6_s0's checkpoint (same build): strict load, 0 missing, 0 unexpected. C5 reader on synthetic records (each failure mode goes red).
* Driver refuses (rc 1, STOP_WAITED_OUT_ARMS, no rollout step, no out folder) with only one ARM_DONE, and with ARM_DONE but no checkpoint (temp path).
* Argv of the 4 T8 rollouts equals T6's banked argv except ckpt / tag / out paths (`ARGV_DIFF.json`, all_pass).
* NOT run (needs T8): rollouts, replays, C2/C3/C5 on T8, the engine, the primary read.

## Launch (the MM launches; not launched here)
`python F:/TanitAD-scratch/rollhist/deepbank/kit7/launch_wmi.py F:\TanitAD-scratch\rollhist\deepbank\next_recov\speeddb\run_speeddb.cmd`
Check: `SPEEDDB.done` (one line), `run_speeddb.rc`, `SPEEDDB_SEQ.json`. Needs no GPU. Do not start before the T8 chain finishes unless waiting is intended (the driver waits by itself).

## Disk (ESTIMATED from T6/T7 sizes, MEASURED sizes of those dirs)
Rollout dumps 2 x 21 MB aged + 2 x 38 MB fresh = ~118 MB under `speeddb/out/t1`; replay records 2 x ~4 MB; replay scratch folders deleted after each replay (logged); reader outputs small. Total ~150 MB on F: (3.2 GB free at build time). Pytest basetemp on C: deleted at the end (see DELETIONS.log).

## Limits
* Route read is implemented and recorded, names nothing. Fresh v_own = v_cam = dump field `v0` (logged speed at window start).
* C4 is read as the share of an arm's aged windows unusable (no tangent or no fresh partner), <= 2 % for T8 and for T6.
* C5 per arm needs `lever3/runs/T8_sK/selfcheck/c5_t8.json` (kit8) and `train/summary.json`.
* A separated CI answers the episode question only (H-ESTIM-SEED-1).
