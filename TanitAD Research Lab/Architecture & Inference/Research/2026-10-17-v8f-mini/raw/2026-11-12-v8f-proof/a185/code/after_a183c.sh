#!/usr/bin/env bash
# after_a183c.sh -- on the pod: starts the ADD185 chain once the ADD183 chain (AM1) has ended, by its DONE file or by its STOP file (PI order "Both, ADD183 first").
# The two cards share no code and no run folder, so a STOP of ADD183 does not hold ADD185. Both chains also take the same GPU lock. Never launches twice.
# Log: /workspace/v8proof/a185/after_a183c.log
set -u
R3=/workspace/v8proof/run_a183
LOG=/workspace/v8proof/a185/after_a183c.log
echo "$(date -u +%FT%TZ) waiter start pid $$" >> "$LOG"
while true; do
  if [ -e "$R3/A183_CHAIN.DONE" ]; then W="DONE"; break; fi
  if [ -e "$R3/STOP.txt" ]; then W="STOP"; break; fi
  sleep 30
done
if [ -e /workspace/v8proof/run_a185/chain.pid ]; then echo "$(date -u +%FT%TZ) run_a185/chain.pid exists: not launching twice" >> "$LOG"; exit 4; fi
echo "$(date -u +%FT%TZ) ADD183 $W seen; launching a185b_chain.py" >> "$LOG"
cd /workspace/v8proof/a185/code || exit 2
setsid nohup nice -n 10 /workspace/v8proof/venv/bin/python -P a185b_chain.py < /dev/null > /workspace/v8proof/a185/chain.out 2>&1 &
echo "$(date -u +%FT%TZ) launched pid $!" >> "$LOG"
