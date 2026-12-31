#!/usr/bin/env bash
# drive_a189.sh -- DEV BOX. ONE launcher for the ADD189 eval-141 E1_s0 re-encode on box 2. NOT run by its builder; the coordinator starts it after ship_a189.sh printed ZZ SHIP A189 OK and the PI's go is in chat.
# Style of drive_a188.sh (no "cmd /c" inside any ssh command; a failed ssh call is counted, never a stop).
# 1 WAIT FOR ITS TURN: the dev-box busy file C:/Users/Admin/box2_ship/BOX2_BUSY.txt is taken with noclobber; while another owner holds it this script polls every A189_POLL_S (120 s) up to A189_WAIT_H (24 h), then exits 1 without a launch
# 2 box-2 preflight (read only, b2_a189_job.py --preflight): LoRA sha, 141 frames files, 141 source clips, D: free, no foreign box-2 busy file, GPU memory guard (more than GPU_IDLE_MIB MiB in use = wait, 3 reads in a row below it to go)
# 3 launch via D:\tanitad\launch.ps1 (CreateFlags 0x08000200) of D:\tanitad\jobs\a189_reencode.cmd (env.cmd, then the job)
# 4 poll with short ssh calls; on A189_REENCODE.DONE or STOP.txt the lock is released. Rerunning after a box-2 reboot resumes (the re-encode skips finished clips).
# Pull and delete afterwards: pull_a189.sh (sha check, then deletes the box-2 output).
set -u
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
PYB='D:\tanitad\venv\Scripts\python.exe'
POLL=${A189_POLL_S:-120}; WAITH=${A189_WAIT_H:-24}; MAXFAIL=${A189_MAXFAIL:-24}; GPUMAX=${A189_GPU_IDLE_MIB:-3000}
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
got=0; t0=$(date +%s)
while :; do
  if ( set -C; echo "v8proof card ADD189: eval-141 re-encode on box 2 since $(ts). Do NOT launch box 2 jobs while this file exists." > $M ) 2>/dev/null; then got=1; break; fi
  [ $(( $(date +%s) - t0 )) -ge $(( WAITH * 3600 )) ] && { echo "ZZA189 waited ${WAITH} h, lock still held: $(cat $M)"; exit 1; }
  echo "$(ts) busy-held, waiting: $(cat $M 2>/dev/null)"; sleep "$POLL"
done
trap 'rm -f $M' EXIT
ok=0; while :; do
  g=$($SSH 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' 2>/dev/null | tr -d '\r' | sort -n | tail -n1)
  case "$g" in ''|*[!0-9]*) echo "$(ts) GPU memory unreadable"; ok=0 ;; *) if [ "$g" -le "$GPUMAX" ]; then ok=$((ok + 1)); else ok=0; fi; echo "$(ts) gpu used ${g} MiB (limit ${GPUMAX}), calm reads ${ok}/3" ;; esac
  [ "$ok" -ge 3 ] && break
  [ $(( $(date +%s) - t0 )) -ge $(( WAITH * 3600 )) ] && { echo "ZZA189 GPU never calm"; exit 1; }
  sleep 60
done
$SSH "$PYB D:\\tanitad\\a189\\code\\b2_a189_job.py --preflight" | tail -n1 | tee /c/Users/Admin/a189_preflight.json
$SSH "$PYB D:\\tanitad\\a189\\code\\b2_a189_job.py --preflight >NUL" || { echo "ZZA189 preflight failed"; exit 2; }
$SSH 'if exist D:\tanitad\a189\STOP.txt (echo STOP-PRESENT) else (echo nostop)' | grep -q nostop || { echo "ZZA189 STOP.txt present on box 2"; exit 3; }
$SSH 'echo @echo off> D:\tanitad\jobs\a189_reencode.cmd & echo call D:\tanitad\env.cmd>> D:\tanitad\jobs\a189_reencode.cmd & echo D:\tanitad\venv\Scripts\python.exe -P D:\tanitad\a189\code\b2_a189_job.py>> D:\tanitad\jobs\a189_reencode.cmd'
$SSH 'powershell -NoProfile -File D:\tanitad\launch.ps1 -Job D:\tanitad\jobs\a189_reencode.cmd -Log D:\tanitad\logs\a189_reencode.log'
fails=0
while :; do
  sleep 120
  s=$($SSH 'if exist D:\tanitad\a189\A189_REENCODE.DONE (echo DONE) else if exist D:\tanitad\a189\STOP.txt (echo STOP) else (echo RUNNING)' 2>/dev/null | tr -d '\r' | tail -n1) || s=""
  case "$s" in
    DONE|STOP|RUNNING) fails=0 ;;
    *) fails=$((fails + 1)); s="SSHFAIL($fails)"; if [ "$fails" -ge "$MAXFAIL" ]; then echo "$(ts) $s: watch ends, job not touched"; break; fi ;;
  esac
  echo "$(ts) $s"
  case "$s" in DONE|STOP) break ;; esac
done
