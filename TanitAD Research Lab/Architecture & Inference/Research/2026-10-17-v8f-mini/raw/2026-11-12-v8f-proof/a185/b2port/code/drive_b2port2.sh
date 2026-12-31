#!/usr/bin/env bash
# drive_b2port.sh -- DEV BOX. Starts and watches the box-2 chain b2_a185_chain.py. NOT run by its builder; the coordinator starts it after the copies are verified and the PI's go is in chat. Copy 2: the nested "cmd /c" broke the parentheses on the remote shell, so the STOP check read a syntax error as a stop.
# 1 dev-box busy lock C:/Users/Admin/box2_ship/BOX2_BUSY.txt, taken with noclobber (same wording rule as chain_rhacc.sh; held -> exit, no launch)
# 2 box-2 preflight (read only) must exit 0
# 3 launch via D:\tanitad\launch.ps1 (CreateFlags 0x08000200) of D:\tanitad\jobs\a185b2_chain.cmd
# 4 poll with short ssh calls; on A185B2_CHAIN.DONE or STOP.txt or a box-2 reboot the lock is released (a reboot: rerun this script, the chain resumes from ckpt_last.pt)
set -u
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
PYB='D:\tanitad\venv\Scripts\python.exe'
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
( set -C; echo "v8proof fork card ADD185 port: five runs on box 2 since $(ts) (b2_a185_chain.py). Do NOT launch box 2 jobs while this file exists." > $M ) 2>/dev/null || { echo "ZZB2PORT busy-held $(cat $M)"; exit 1; }
trap 'rm -f $M' EXIT
$SSH "$PYB D:\\tanitad\\a185b2\\code\\b2_a185_chain.py --preflight" | tail -n1 | tee /tmp/b2port_preflight.json
$SSH "$PYB D:\\tanitad\\a185b2\\code\\b2_a185_chain.py --preflight >NUL" || { echo "ZZB2PORT preflight failed"; exit 2; }
$SSH 'if exist D:\tanitad\a185b2\run_a185b2\STOP.txt (echo STOP-PRESENT) else (echo nostop)' | grep -q nostop || { echo "ZZB2PORT STOP.txt present on box 2"; exit 3; }
# the job file: two lines written by cmd echo with literal backslashes
$SSH 'echo @echo off> D:\tanitad\jobs\a185b2_chain.cmd & echo D:\tanitad\venv\Scripts\python.exe -P D:\tanitad\a185b2\code\b2_a185_chain.py>> D:\tanitad\jobs\a185b2_chain.cmd'
$SSH 'powershell -NoProfile -File D:\tanitad\launch.ps1 -Job D:\tanitad\jobs\a185b2_chain.cmd -Log D:\tanitad\logs\a185b2_chain.log'
while :; do
  sleep 300
  s=$($SSH 'if exist D:\tanitad\a185b2\run_a185b2\A185B2_CHAIN.DONE (echo DONE) else if exist D:\tanitad\a185b2\run_a185b2\STOP.txt (echo STOP) else (echo RUNNING)' 2>/dev/null | tr -d '\r' | tail -n1)
  echo "$(ts) $s"
  case "$s" in DONE|STOP) break ;; esac
done
