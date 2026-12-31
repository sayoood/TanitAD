#!/usr/bin/env bash
# watch_chain_join.sh -- MM waiter for the lever 3 arm chain (2026-11-29).
# Exits (waking the MM) on the first of:
#   1. merged/join_union.npz rewritten (each arm's --fit-join) with a sha256 other than the one the four gate tokens bind;
#   2. the chain's rc file rewritten (chain finished or failed);
#   3. no l3_chain.py python process for two checks in a row while the rc file is unchanged (silent death);
#   4. 48 h.
# A rewrite with the gated sha256 is logged to ROOT/keep/JOIN_REWRITE_CHECK.txt and watching continues.
R=C:/Users/Admin/lever3
J=$R/merged/join_union.npz
GOOD=4d3d5169e0c7760c1b5f3e78eb1c9b09918486974601116ca3822705a493a597
LOG=$R/keep/JOIN_REWRITE_CHECK.txt
J0=$(stat -c %Y "$J")
RC0=$(stat -c %Y "$R/done_l3_loop.rc")
END=$(( $(date +%s) + 48*3600 ))
NEXT_PS=0
DEAD=0
ts() { date -u +%FT%TZ; }
echo "$(ts) watching: join mtime $J0, rc mtime $RC0" >> "$LOG"
while :; do
  jm=$(stat -c %Y "$J" 2>/dev/null || echo 0)
  if [ "$jm" != "$J0" ]; then
    sleep 20
    s1=$(stat -c %s "$J" 2>/dev/null || echo 0); sleep 15; s2=$(stat -c %s "$J" 2>/dev/null || echo 0)
    jm2=$(stat -c %Y "$J" 2>/dev/null || echo 0)
    if [ "$s1" = "$s2" ] && [ "$s1" != "0" ] && [ "$jm2" = "$(stat -c %Y "$J" 2>/dev/null || echo 0)" ]; then
      h=$(sha256sum "$J" | cut -d' ' -f1)
      echo "$(ts) join rewritten (mtime $jm2, size $s2) sha256 $h" >> "$LOG"
      if [ "$h" != "$GOOD" ]; then
        echo "$(ts) ZZ JOIN SHA CHANGED ZZ $h (gated $GOOD)"; exit 0
      fi
      echo "$(ts) join rewrite matches the gated sha256"
      J0=$jm2
    fi
  fi
  rm_=$(stat -c %Y "$R/done_l3_loop.rc" 2>/dev/null || echo 0)
  if [ "$rm_" != "$RC0" ]; then
    sleep 5
    echo "$(ts) ZZ CHAIN RC ZZ $(cat "$R/done_l3_loop.rc") | $(cat "$R/done_l3/LOOP.rc" 2>/dev/null)"; exit 0
  fi
  now=$(date +%s)
  if [ "$now" -ge "$NEXT_PS" ]; then
    n=$(powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'l3_chain' }).Count" | tr -d '\r ')
    if [ "$n" = "0" ]; then DEAD=$((DEAD+1)); else DEAD=0; fi
    if [ "$DEAD" -ge 2 ]; then echo "$(ts) ZZ CHAIN DEAD ZZ no l3_chain.py process, rc unchanged"; exit 0; fi
    NEXT_PS=$((now + 600))
  fi
  if [ "$now" -ge "$END" ]; then echo "$(ts) ZZ WATCH TIMEOUT 48h ZZ"; exit 0; fi
  sleep 30
done
