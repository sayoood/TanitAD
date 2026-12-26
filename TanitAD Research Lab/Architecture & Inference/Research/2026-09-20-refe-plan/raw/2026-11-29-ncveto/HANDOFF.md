# HANDOFF -- NC-veto feasibility (started 2026-11-29 ~14:15 local)

State: three detached shards (`run/run_shard{0,1,2}.cmd`, NAVSIM venv, low priority, CPU only, ~0.9-1.3 s/token, 4,049 tokens each, ETA ~75-90 min) write `full/nc_{i}of3_partNNNN.npz` (100 tokens per part, resumable: relaunch the same cmd and finished parts are skipped) and `full/DONE_{i}of3` (content: `c_table_mismatch=0` expected).
A detached waiter (`run/wait_then_analyse.py`) runs `nc_analyse.py` when all three DONE files exist and writes `ANALYSE_DONE` (rc), `NC_FEASIBILITY.json`, `NC_RESULTS_AUTO.md`, and `NC_FEASIBILITY.md` (auto headline + `NC_FEASIBILITY_static.md` + auto results). Log: `run/analyse.log`.

Exact next step if the waiter died: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -W ignore E:/Projects/TanitAD-artifacts/ncveto/nc_analyse.py`.

Checks to read before quoting anything (in NC_RESULTS_AUTO.md / JSON): control c == table nc (777,344 / 777,344 expected), c2 == c (same count), variant c veto == FILTER_ORACLE F_nc (+0.808 [0.567, 1.061], 140 switched, 138 better). If any control fails, the numbers are void.

Cleanup (own data only, after the MM lands the deliverables): delete `E:/Projects/TanitAD-artifacts/ncveto/full/` (npz parts, re-creatable from `nc_dump.py`) and `run/*.log`. Keep NC_FEASIBILITY.md/.json, NC_RESULTS_AUTO.md, scripts.
