#!/usr/bin/env bash
# drive_a187.sh -- DEV BOX. Starts and watches the box-2 chain b2_a187_chain.py. NOT run by its builder; the coordinator starts it after ship_a187.py has verified the code and the PI's go is in chat.
# Built from drive_b2port2.sh (NOT drive_b2port.sh: a nested "cmd /c" breaks the parentheses on the remote shell, so a STOP check read a syntax error as a stop). No "cmd /c" inside any ssh command here.
# 1 dev-box busy lock C:/Users/Admin/box2_ship/BOX2_BUSY.txt (the same file as ADD185's driver), taken with noclobber; held -> exit, no launch
# 2 box-2 preflight (read only) must exit 0
# 3 launch via D:\tanitad\launch.ps1 (CreateFlags 0x08000200) of D:\tanitad\jobs\a187_chain.cmd
# 4 poll with short ssh calls; a failed ssh call is NOT a stop: it is counted and the loop goes on (MAXFAIL failures in a row end the watch, the chain keeps running on box 2 and a rerun resumes the watch).
#   On A187_CHAIN.DONE or STOP.txt the lock is released (a box-2 reboot: rerun this script, the chain resumes from ckpt_last.pt).
set -u
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
PYB='D:\tanitad\venv\Scripts\python.exe'
PF=${A187_PREFLIGHT_OUT:-/c/Users/Admin/a187_preflight.json}
MAXFAIL=${A187_MAXFAIL:-24}
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
( set -C; echo "v8proof card ADD187: two runs on box 2 since $(ts) (b2_a187_chain.py). Do NOT launch box 2 jobs while this file exists." > $M ) 2>/dev/null || { echo "ZZA187 busy-held $(cat $M)"; exit 1; }
trap 'rm -f $M' EXIT
$SSH "$PYB D:\\tanitad\\a187\\code\\b2_a187_chain.py --preflight" | tail -n1 | tee "$PF"
$SSH "$PYB D:\\tanitad\\a187\\code\\b2_a187_chain.py --preflight >NUL" || { echo "ZZA187 preflight failed"; exit 2; }
$SSH 'if exist D:\tanitad\a187\run_a187\STOP.txt (echo STOP-PRESENT) else (echo nostop)' | grep -q nostop || { echo "ZZA187 STOP.txt present on box 2"; exit 3; }
# the job file: two lines written by cmd echo with literal backslashes
$SSH 'echo @echo off> D:\tanitad\jobs\a187_chain.cmd & echo D:\tanitad\venv\Scripts\python.exe -P D:\tanitad\a187\code\b2_a187_chain.py>> D:\tanitad\jobs\a187_chain.cmd'
$SSH 'powershell -NoProfile -File D:\tanitad\launch.ps1 -Job D:\tanitad\jobs\a187_chain.cmd -Log D:\tanitad\logs\a187_chain.log'
fails=0
while :; do
  sleep 300
  s=$($SSH 'if exist D:\tanitad\a187\run_a187\A187_CHAIN.DONE (echo DONE) else if exist D:\tanitad\a187\run_a187\STOP.txt (echo STOP) else (echo RUNNING)' 2>/dev/null | tr -d '\r' | tail -n1) || s=""
  case "$s" in
    DONE|STOP|RUNNING) fails=0 ;;
    *) fails=$((fails + 1)); s="SSHFAIL($fails)"; if [ "$fails" -ge "$MAXFAIL" ]; then echo "$(ts) $s: watch ends, chain not touched"; break; fi ;;
  esac
  echo "$(ts) $s"
  case "$s" in DONE|STOP) break ;; esac
done
