#!/usr/bin/env bash
# drive_a190.sh -- DEV BOX. ONE launcher for the ADD190 job on box 2 (E0 route control, E1_s0 whole-clip re-encode of read set P, states, read). NOT run by its builder; the coordinator starts it
# after ship_a190.sh printed ZZ SHIP A190 OK. Style of drive_a189.sh (no "cmd /c" inside an ssh command; a failed ssh call is counted, never a stop).
# 1 WAIT FOR ITS TURN: the dev-box busy file C:/Users/Admin/box2_ship/BOX2_BUSY.txt is taken with noclobber; while another owner holds it this script polls every A190_POLL_S (120 s) up to A190_WAIT_H (24 h)
# 2 wait for 3 calm GPU reads (<= 3000 MiB), box-2 preflight (read only, b2_a190_job.py --preflight; the job re-checks F: inside its own wrapper)
# 3 launch D:\tanitad\jobs\a190_run.cmd via D:\tanitad\launch.ps1 (CreateFlags 0x08000200), poll every 120 s for D:\tanitad\a190\run\A190.DONE or STOP.txt
# 4 the lock is released at the end ONLY if its text is this script's own. Rerunning after a box-2 reboot resumes (markers, finished clips).
# ROOT=run by default; A190_JOB=a190_power.cmd with A190_ROOT=power runs the CPU-only power phase instead (no GPU wait).
set -u
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
PYB='D:\tanitad\venv\Scripts\python.exe'
JOB=${A190_JOB:-a190_run.cmd}; ROOTN=${A190_ROOT:-run}
POLL=${A190_POLL_S:-120}; WAITH=${A190_WAIT_H:-24}; MAXFAIL=${A190_MAXFAIL:-24}; GPUMAX=${A190_GPU_IDLE_MIB:-3000}
TAG="v8proof card ADD190"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
t0=$(date +%s)
while :; do
  if ( set -C; echo "$TAG: box 2 job $JOB since $(ts). Do NOT launch box 2 jobs while this file exists." > $M ) 2>/dev/null; then break; fi
  [ $(( $(date +%s) - t0 )) -ge $(( WAITH * 3600 )) ] && { echo "ZZA190 waited ${WAITH} h, lock still held: $(cat $M)"; exit 1; }
  echo "$(ts) busy-held, waiting: $(cat $M 2>/dev/null)"; sleep "$POLL"
done
trap 'grep -q "$TAG" $M 2>/dev/null && rm -f $M' EXIT
if [ "$JOB" = a190_run.cmd ]; then
  ok=0; while :; do
    g=$($SSH 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' 2>/dev/null | tr -d '\r' | sort -n | tail -n1)
    case "$g" in ''|*[!0-9]*) echo "$(ts) GPU memory unreadable"; ok=0 ;; *) if [ "$g" -le "$GPUMAX" ]; then ok=$((ok + 1)); else ok=0; fi; echo "$(ts) gpu used ${g} MiB (limit ${GPUMAX}), calm reads ${ok}/3" ;; esac
    [ "$ok" -ge 3 ] && break
    [ $(( $(date +%s) - t0 )) -ge $(( WAITH * 3600 )) ] && { echo "ZZA190 GPU never calm"; exit 1; }
    sleep 60
  done
fi
$SSH 'if exist D:\tanitad\rhacc10k\BOX2_BUSY.txt (echo BUSY2) else (echo free2)' | tr -d '\r' | tail -n1 | grep -q free2 || { echo "ZZA190 box-2 busy file present"; exit 2; }
$SSH "$PYB D:\\tanitad\\a190\\code\\b2_a190_job.py --preflight --root D:/tanitad/a190/$ROOTN" | tail -n1 | tee /c/Users/Admin/a190_preflight.json
$SSH "if exist D:\\tanitad\\a190\\$ROOTN\\STOP.txt (echo STOP-PRESENT) else (echo nostop)" | grep -q nostop || { echo "ZZA190 STOP.txt present on box 2"; exit 3; }
$SSH "powershell -NoProfile -File D:\\tanitad\\launch.ps1 -Job D:\\tanitad\\jobs\\$JOB -Log D:\\tanitad\\logs\\a190_$ROOTN.log"
fails=0
while :; do
  sleep 120
  s=$($SSH "if exist D:\\tanitad\\a190\\$ROOTN\\A190.DONE (echo DONE) else if exist D:\\tanitad\\a190\\$ROOTN\\STOP.txt (echo STOP) else (echo RUNNING)" 2>/dev/null | tr -d '\r' | tail -n1) || s=""
  case "$s" in
    DONE|STOP|RUNNING) fails=0 ;;
    *) fails=$((fails + 1)); s="SSHFAIL($fails)"; if [ "$fails" -ge "$MAXFAIL" ]; then echo "$(ts) $s: watch ends, job not touched"; break; fi ;;
  esac
  echo "$(ts) $s"
  case "$s" in DONE|STOP) break ;; esac
done
$SSH "powershell -NoProfile -Command \"Get-Content -Tail 3 D:\\tanitad\\logs\\a190_$ROOTN.log\"" 2>/dev/null | tr -d '\r'
