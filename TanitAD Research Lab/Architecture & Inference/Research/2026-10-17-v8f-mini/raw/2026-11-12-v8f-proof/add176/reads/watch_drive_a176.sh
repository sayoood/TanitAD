#!/bin/bash
# wakes the coordinator on the ADD176 box-2 drive's end marker (or a dead driver)
LOG=F:/TanitAD-scratch/v8proof/add176/reads/drive_a176.out
while true; do
  if grep -q "ZZA176-DONE" "$LOG"; then echo "EVENT DONE $(date -u +%FT%TZ)"; tail -5 "$LOG"; exit 0; fi
  if grep -q "ZZA176-STOP" "$LOG"; then echo "EVENT STOP $(date -u +%FT%TZ)"; tail -15 "$LOG"; exit 0; fi
  if ! tasklist //FI "PID eq 48648" 2>/dev/null | grep -q 48648; then
    sleep 60
    if ! grep -q "ZZA176-" "$LOG"; then echo "EVENT DEAD driver pid 48648 gone $(date -u +%FT%TZ)"; tail -15 "$LOG"; exit 0; fi
  fi
  sleep 300
done
