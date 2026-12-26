#!/bin/bash
# note ADD175_N2: polls box 2 every 60 s for N2_DONE.txt / N2_STOP.txt / a dead job. Prints ONE line (EVENT N2_DONE | EVENT N2_STOP | EVENT DEAD) and exits. (--once: single poll)
F='post-quantum|store now|openssh.com|upgraded'
r() { timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2 "$1" 2>&1 | grep -v -i -E "$F" | tr -d '\r'; }
miss=0
while true; do
  out=$(r 'if exist D:\tanitad\encdist\N2_DONE.txt (echo STATE_DONE) else if exist D:\tanitad\encdist\N2_STOP.txt (echo STATE_STOP) else (echo STATE_RUN) & tasklist /fo csv /nh /fi "imagename eq python.exe"')
  if echo "$out" | grep -q STATE_DONE; then echo "EVENT N2_DONE"; exit 0; fi
  if echo "$out" | grep -q STATE_STOP; then echo "EVENT N2_STOP"; exit 0; fi
  if [ -n "$out" ]; then
    miss=0
    n=$(echo "$out" | grep -c '"python.exe"')
    if [ "$n" -lt 1 ]; then dead=$((dead+1)); else dead=0; fi
    if [ "${dead:-0}" -ge 3 ]; then echo "EVENT DEAD"; exit 0; fi     # three consecutive polls (3 min) with no python.exe and no marker
  else
    miss=$((miss+1)); if [ "$miss" -ge 30 ]; then echo "EVENT DEAD"; exit 0; fi   # 30 min without an ssh answer
  fi
  [ "$1" = "--once" ] && { echo "EVENT NONE"; exit 0; }
  sleep 60
done
