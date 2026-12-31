#!/bin/bash
# MM 2026-12-02 ~19:15Z. Wakes the MM when the FORECAST-FIRST rule decides (FCST_FIRST.decision.json) or its driver (cmd 8784) is gone.
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -qw "$1"; }
D=/e/Projects/TanitAD-artifacts/mm/seq
while true; do
  [ -f $D/FCST_FIRST.decision.json ] && { echo "EVENT FF decision: $(cat $D/FCST_FIRST.decision.json)"; tail -4 $D/fcst_first.log; exit 0; }
  alive 8784 || { echo "EVENT FF driver cmd 8784 gone"; tail -4 $D/fcst_first.log; exit 0; }
  sleep 300
done
