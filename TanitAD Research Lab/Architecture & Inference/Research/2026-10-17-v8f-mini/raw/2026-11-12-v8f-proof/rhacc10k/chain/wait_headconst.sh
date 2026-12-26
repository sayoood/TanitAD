#!/usr/bin/env bash
# wait_headconst.sh -- card ADD154: waits for box 2 by script (no model turns). Launches chain_rhacc.sh headconst_qall once C:/Users/Admin/box2_ship/BOX2_BUSY.txt
# has been absent for 15 consecutive minutes (another session's job sequence may release the marker briefly between jobs); a busy-held refusal restarts the count.
# Gives up after 14 h. Markers: ZZWAIT-LAUNCH <utc>, ZZWAIT-GIVEUP <utc>, then the chain's own ZZRHACC-END line.
set -u
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
CH=/f/TanitAD-scratch/v8proof/rhacc10k/chain
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
free=0; t0=$(date +%s)
while :; do
  if [ $(( $(date +%s) - t0 )) -gt 50400 ]; then echo "ZZWAIT-GIVEUP $(ts)"; exit 1; fi
  if [ -f "$M" ]; then free=0; else free=$((free + 1)); fi
  if [ "$free" -ge 15 ]; then
    echo "ZZWAIT-LAUNCH $(ts)"
    bash "$CH/chain_rhacc.sh" headconst_qall rhacc10k > "$CH/chain_headconst_qall.out" 2>&1
    last=$(tail -n 1 "$CH/chain_headconst_qall.out")
    echo "$(ts) chain: $last"
    case "$last" in *busy-held*) free=0 ;; *) exit 0 ;; esac
  fi
  sleep 60
done
