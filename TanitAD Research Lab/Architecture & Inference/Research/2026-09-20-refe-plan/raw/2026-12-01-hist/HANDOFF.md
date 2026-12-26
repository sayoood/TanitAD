# HANDOFF: PREREG_HIST oracle dump (written 2026-12-01 05:05 dev-box time)

**State:** build and smoke are DONE and all-green; the full dump chain was launched detached at 05:02 (WMI; `cmd /c chain.cmd` pid 62048). CPU only.
The chain runs shards 0/3, 1/3, 2/3 SERIALLY, each through `mm/commitlog/cgate.py` (floor 4000 MB = max(4000, measured peak commit 603 MB + 2000); max gate wait 21600 s).
Measured speed 1.2-1.4 s/token (200-token smoke: 275 s) => ~1.5 h per shard of 4,049 tokens, ~4.7 h total, ETA about 09:45-10:00.

**Check (no python needed):**
- `E:/Projects/TanitAD-artifacts/ttcveto/hist/chain.log` (shard start/DONE lines), `full_shard{0,1,2}.log` (one line per token; last line `ZZHIST_DONE`), `full/DONE_{0,1,2}of3`.
- Finished = file `CHAIN.DONE`. Failed = file `CHAIN.FAILED` (names the shard; cause in that shard log). The chain is resumable: finished parts and shards are skipped.
- Alive check: process `cmd.exe /c ...hist\chain.cmd` and `python.exe ... ttc_dump_hist.py --shard N/3` (match executable + script name, never `pgrep -f`).
- Relaunch only if dead and no CHAIN.DONE: `export CMDFILE='E:\Projects\TanitAD-artifacts\ttcveto\hist\chain.cmd'; powershell -NoProfile -Command - < E:/Projects/TanitAD-artifacts/ttcveto/hist/launch_chain.ps1.txt`

**Exact next step (after CHAIN.DONE, by a fresh agent; numpy only, ~1-3 min):**
```
C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 4000 1800 -- C:/Users/Admin/navsim-crun/venv/Scripts/python.exe E:/Projects/TanitAD-artifacts/ttcveto/hist/ttc_analyse_hist.py E:/Projects/TanitAD-artifacts/ttcveto/hist/full E:/Projects/TanitAD-artifacts/ttcveto/hist/result
```
It imports `ttc_analyse_f2.py`, builds a combined dump in `result/comb/` (deleted at the end) and writes `result/HIST_RESULTS.md` + `.json`: all s3 controls, fallback shares, the four-variant table,
paired differences, closure rho, every separated-worse row, and the PREREG s4 OUTCOME (H2-WORTH | H1-ONLY | HISTORY-WEAK | INVALID). Then the MM lands the package and sets the temporal arm's frame count per the outcome.
Check on the full set: CTRL-H-ALIGN rate (smoke 99.48 %, bar 99 %) and h2m fallback share (smoke 8.4 %, FALLBACK-HEAVY above 10 %). Any control FAIL = INVALID: fix the instrument, no rule moves.

**Never touch:** `mft/` artifacts, PREREG_HIST.md / .sha256. The dev-box GPU is training: no second python beside the chain unless the commit gate allows.
**Temp:** `hist/tmp/` holds small run scripts and a probe (kept as evidence). The analyser deletes its own `comb/`. Nothing else to delete.
