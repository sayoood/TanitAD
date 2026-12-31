#!/bin/bash
# MM 2026-12-02. Runs run_fcst_chain.sh only after the GPU dump sequencer AND the D7 driver have ended.
# Why: the forecast training needs ~13.9 GB commit (1 worker, ESTIMATED); the VDAC/D7 harness needs ~5.5 GB; a quiet box has ~17 GB free (ESTIMATED).
# They cannot co-run, and the D7 verdict (largest measured ceiling) has priority.  Without this ordering a race decides, and a training that wins delays D7 by ~36 h.
#   Proceeds when: mm/seq/after_shuf_seq.DONE  AND  (F:/vagt_run/joint/markers/D7.DONE or D7.FAILED)   -- or inputs/SKIP_D7_WAIT exists
#   Holds while:   F:/vagt_fcst_run/inputs/HOLD exists (the MM's brake, e.g. after a D7.FAILED that will be relaunched)
SEQ=/e/Projects/TanitAD-artifacts/mm/seq/after_shuf_seq.DONE
D7M=/f/vagt_run/joint/markers
IN=/f/vagt_fcst_run/inputs
LOG=/f/vagt_fcst_run/logs/after_d7.log
mkdir -p "$IN" "$(dirname "$LOG")"
say() { echo "[$(date -u +%FT%TZ)] AFTERD7 $*" | tee -a "$LOG"; }
say "start pid $$"
n=0
while :; do
  if [ -f "$IN/HOLD" ]; then [ $((n % 30)) -eq 0 ] && say "HOLD present: waiting"; n=$((n+1)); sleep 120; continue; fi
  if [ -f "$IN/SKIP_D7_WAIT" ]; then say "SKIP_D7_WAIT present: proceeding"; break; fi
  if [ -f "$SEQ" ] && { [ -f "$D7M/D7.DONE" ] || [ -f "$D7M/D7.FAILED" ]; }; then
    say "sequencer DONE and D7 ended ($(ls $D7M/D7.DONE $D7M/D7.FAILED 2>/dev/null | tr '\n' ' ')): proceeding"; break
  fi
  [ $((n % 30)) -eq 0 ] && say "waiting: seq $( [ -f "$SEQ" ] && echo DONE || echo running), D7 $( ls $D7M/D7.DONE $D7M/D7.FAILED 2>/dev/null | head -1 | grep -q . && echo ended || echo running)"
  n=$((n+1)); sleep 120
done
say "exec run_fcst_chain.sh"
exec bash /e/Projects/TanitAD-artifacts/vagt/forecast/chain/run_fcst_chain.sh
