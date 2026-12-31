#!/usr/bin/env bash
# drive_a191.sh -- DEV BOX. ONE launcher for the ADD191 job on box 2 (CPU only, 4 to 8 threads, below normal priority: no dev-box GPU lock is taken). NOT run by its builder; the coordinator starts it after
# ship_a191.sh printed ZZ SHIP A191 OK. Style of drive_a190.sh (no "cmd /c" inside an ssh command; a failed ssh call is counted, never a stop).
#  1 read-only preflight on box 2 (b2_a191_job.py --preflight): inputs, checkpoint sha256, D: free
#  2 launch D:\tanitad\jobs\<A191_JOB> via D:\tanitad\launch.ps1 (CreateFlags 0x08000200), poll every 120 s for D:\tanitad\a191\<root>\A191.DONE or STOP.txt
# A191_JOB=a191_run.cmd A191_ROOT=run (default, the real job) | a191_detect.cmd + detect (planted blocks on F0 only) | a191_rehearse.cmd + rehearse. Rerunning after a box-2 reboot resumes (markers).
set -u
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
PYB='D:\tanitad\venv\Scripts\python.exe'
JOB=${A191_JOB:-a191_run.cmd}; ROOTN=${A191_ROOT:-run}
MAXFAIL=${A191_MAXFAIL:-24}
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
$SSH "$PYB D:\\tanitad\\a191\\code\\b2_a191_job.py --preflight --root D:/tanitad/a191/$ROOTN" | tail -n1 | tee /c/Users/Admin/a191_preflight.json
$SSH "if exist D:\\tanitad\\a191\\$ROOTN\\STOP.txt (echo STOP-PRESENT) else (echo nostop)" | grep -q nostop || { echo "ZZA191 STOP.txt present on box 2"; exit 3; }
$SSH "powershell -NoProfile -File D:\\tanitad\\launch.ps1 -Job D:\\tanitad\\jobs\\$JOB -Log D:\\tanitad\\logs\\a191_$ROOTN.log"
fails=0
while :; do
  sleep 120
  s=$($SSH "if exist D:\\tanitad\\a191\\$ROOTN\\A191.DONE (echo DONE) else if exist D:\\tanitad\\a191\\$ROOTN\\STOP.txt (echo STOP) else (echo RUNNING)" 2>/dev/null | tr -d '\r' | tail -n1) || s=""
  case "$s" in
    DONE|STOP|RUNNING) fails=0 ;;
    *) fails=$((fails + 1)); s="SSHFAIL($fails)"; if [ "$fails" -ge "$MAXFAIL" ]; then echo "$(ts) $s: watch ends, job not touched"; break; fi ;;
  esac
  echo "$(ts) $s"
  case "$s" in DONE|STOP) break ;; esac
done
$SSH "powershell -NoProfile -Command \"Get-Content -Tail 3 D:\\tanitad\\logs\\a191_$ROOTN.log\"" 2>/dev/null | tr -d '\r'
