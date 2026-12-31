#!/bin/bash
# d1_devbox_chain.sh -- MM 4a3d05 2026-11-29: wait (script polling, 300 s, <= 16 h) until Thor's D1 read roll stops at AWAIT-S6C, then run the dev-box half
# (d1_s6c_pull_score.sh REAL). Ends early, WITHOUT scoring, when the Thor waiter held, the roll aborted, or the roll exited without AWAIT-S6C.
export PATH="/usr/bin:/bin:$PATH"
H=C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/4a3d05c7-0ead-4eba-a77c-659814aeb9bf/scratchpad/k2dc/d1tree
OUT=/home/nvidia/r8ns/r9e3/runs/D1_READ
th() { timeout 120 ssh -n -o ConnectTimeout=20 tanitad-thor-wifi "$1" 2>/dev/null | tr -d '\r'; }
for i in $(seq 1 192); do
  st=$(th "w=\$(grep -E 'WAITER-HOLD|LAUNCHED' /home/nvidia/r8ns/r9e3/d1read/WAITER.log | tail -1); a=\$(grep -cE 'AWAIT-S6C' $OUT/ROLL_STATUS.txt 2>/dev/null); [ -e $OUT/ROLL_ABORTED ] && b=1 || b=0; echo \"W=\$w|A=\${a:-0}|B=\$b\"")
  case "$st" in
    *WAITER-HOLD*) echo "ZZD1CHAIN-THORHOLD $st"; exit 7;;
    *"|B=1"*) echo "ZZD1CHAIN-ROLLABORT $st $(th "cat $OUT/ROLL_ABORTED" | tr '\n' ' ' | cut -c1-300)"; exit 7;;
    *"|A=0|"*|"") : ;;
    *"|A="[1-9]*) echo "ZZD1CHAIN-AWAIT $(date -u +%FT%TZ) $st"; bash $H/d1_s6c_pull_score.sh; RC=$?; echo "ZZD1CHAIN-SCORED rc $RC"; exit $RC;;
  esac
  sleep 300
done
echo "ZZD1CHAIN-TIMEOUT no AWAIT-S6C in 16 h: $st"; exit 8
