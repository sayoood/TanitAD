#!/bin/bash
# l7ns2_read_watch.sh -- MM 2026-12-04. Exits (waking the MM) when the L7-NS-2 READ driver (chain/read_chain.py) finishes (READ.DONE), any live failure marker appears, or the read driver dies.
# Markers dir: l7ns2_build/chain/markers. Prints the reason and the last status lines.
M=E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns2_build/chain/markers
S=E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns2_build/chain/STATUS.txt
n=0
while :; do
  n=$((n+1))
  if [ -e "$M/READ.DONE" ]; then echo "WATCH_EXIT read_done $(date -u +%FT%TZ)"; break; fi
  # live failure markers only (history markers are renamed *.prev / *.attemptN and must not trip the watch)
  f=$(ls "$M" 2>/dev/null | grep -E '(FAILED|REFUSED|STOPPED)(\.chain)?$|^STOPPED_' | head -3 | tr '\n' ' ')
  if [ -n "$f" ]; then echo "WATCH_EXIT failure_markers: $f $(date -u +%FT%TZ)"; break; fi
  if [ -s "$M/read_chain.pid" ]; then
    p=$(tr -dc 0-9 < "$M/read_chain.pid")
    if [ -n "$p" ] && ! tasklist //FI "PID eq $p" 2>/dev/null | grep -q " $p "; then
      sleep 30
      if [ ! -e "$M/READ.DONE" ] && ! tasklist //FI "PID eq $p" 2>/dev/null | grep -q " $p "; then
        echo "WATCH_EXIT driver_pid_${p}_gone_without_DONE $(date -u +%FT%TZ)"; break
      fi
    fi
  fi
  [ $n -gt 2160 ] && { echo "WATCH_EXIT watch_timeout_36h $(date -u +%FT%TZ)"; break; }
  sleep 60
done
ls "$M"; tail -4 "$S" 2>/dev/null
