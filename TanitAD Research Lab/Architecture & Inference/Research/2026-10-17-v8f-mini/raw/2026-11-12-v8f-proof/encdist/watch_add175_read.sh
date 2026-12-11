#!/bin/bash
# Polls box 2 every 10 min for READ_DONE.txt / READ_STOP.txt / a dead read job. Prints ONE EVENT line and exits. (--once: single poll)
F='post-quantum|store now|openssh.com|upgraded'
r() { timeout 120 ssh -o ConnectTimeout=20 tanitad-box2 "$1" 2>&1 | grep -v -i -E "$F" | tr -d '\r'; }
ts() { date -u +%FT%TZ; }
while true; do
  out=$(r 'if exist D:\tanitad\encdist\READ_DONE.txt (echo STATE_DONE) else if exist D:\tanitad\encdist\READ_STOP.txt (echo STATE_STOP) else (echo STATE_RUN) & tasklist /fo csv /nh /fi "imagename eq python.exe" & type D:\tanitad\encdist\logs\read.log')
  if echo "$out" | grep -q STATE_DONE; then echo "EVENT DONE $(ts) $(echo "$out" | grep -E 'ZZREAD|RC' | tail -3 | tr '\n' '|')"; exit 0; fi
  if echo "$out" | grep -q STATE_STOP; then echo "EVENT STOP $(ts) $(r 'type D:\tanitad\encdist\READ_STOP.txt')"; exit 0; fi
  if [ -z "$out" ]; then echo "EVENT NOSSH $(ts)"; [ "$1" = "--once" ] && exit 0; sleep 600; continue; fi
  n=$(echo "$out" | grep -c '"python.exe"')
  # the orchestrator python is one process; a live read adds a launcher + worker pair (>= 3 python.exe)
  if [ "$n" -lt 3 ]; then echo "EVENT DEAD $(ts) python.exe count $n; log tail: $(echo "$out" | tail -2 | tr '\n' '|')"; exit 0; fi
  [ "$1" = "--once" ] && { echo "EVENT NONE $(ts) $(echo "$out" | tail -1)"; exit 0; }
  sleep 600
done
