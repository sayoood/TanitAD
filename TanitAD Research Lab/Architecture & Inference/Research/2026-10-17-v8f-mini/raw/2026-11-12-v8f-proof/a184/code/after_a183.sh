#!/usr/bin/env bash
# after_a183.sh -- on the pod: starts the ADD184 chain only after the ADD183 chain has finished (PI order "Both, ADD183 first").
# Exits without launching if ADD183 writes STOP.txt (the coordinator decides then), or if run_a184 already holds a chain.pid.
# Log: /workspace/v8proof/a184/after_a183.log
set -u
R3=/workspace/v8proof/run_a183
LOG=/workspace/v8proof/a184/after_a183.log
echo "$(date -u +%FT%TZ) waiter start pid $$" >> "$LOG"
while true; do
  if [ -e "$R3/A183_CHAIN.DONE" ]; then break; fi
  if [ -e "$R3/STOP.txt" ]; then echo "$(date -u +%FT%TZ) ADD183 STOP.txt present: not launching ADD184" >> "$LOG"; exit 3; fi
  sleep 60
done
if [ -e /workspace/v8proof/run_a184/chain.pid ]; then echo "$(date -u +%FT%TZ) run_a184/chain.pid exists: not launching twice" >> "$LOG"; exit 4; fi
echo "$(date -u +%FT%TZ) ADD183 DONE seen; launching a184_chain.py" >> "$LOG"
cd /workspace/v8proof/a184/code || exit 2
setsid nohup nice -n 10 /workspace/v8proof/venv/bin/python -P a184_chain.py < /dev/null > /workspace/v8proof/a184/chain.out 2>&1 &
echo "$(date -u +%FT%TZ) launched pid $!" >> "$LOG"
