#!/usr/bin/env bash
# Memory-gated launcher (MM rule: a python job only when free commit memory >= 10 GB). Polls every 30 s, gives up after $MAXW s.
# usage: run_gated.sh <outdir> <maxwait_s> <python args...>
set -u
OUT="${1:?outdir}"; MAXW="${2:?maxwait}"; shift 2
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
mkdir -p "$OUT"
LOG="$OUT/run.log"
t0=$(date +%s)
while :; do
  kb=$(powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory" | tr -d '\r ')
  now=$(date +%s)
  echo "$(date -u +%FT%TZ) free_commit_kb=$kb" >> "$OUT/gate.log"
  if [ "${kb:-0}" -ge 10485760 ]; then break; fi
  if [ $((now - t0)) -ge "$MAXW" ]; then echo "GATE_TIMEOUT after $((now - t0)) s (free commit ${kb} kB < 10 GB)" >> "$OUT/gate.log"; exit 75; fi
  sleep 30
done
echo "GATE_OPEN $(date -u +%FT%TZ)" >> "$OUT/gate.log"
"$PY" -u "$@" > "$LOG" 2>&1
rc=$?
echo "RC=$rc $(date -u +%FT%TZ)" >> "$OUT/gate.log"
exit $rc
