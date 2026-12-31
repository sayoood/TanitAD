#!/usr/bin/env bash
# watch_read_seq.sh -- MM waiter for read/read_seq.py (2026-11-30). Exits on READ_SEQ.done, on no read_seq.py process for two checks in a row
# (silent death), or at 48 h. Progress lines (one per finished step) are printed as the record grows.
D=F:/TanitAD-scratch/rollhist/lever3/read
END=$(( $(date +%s) + 48*3600 ))
DEAD=0; N0=0
while :; do
  if [ -f "$D/READ_SEQ.done" ]; then echo "$(date -u +%FT%TZ) ZZ READ SEQ DONE ZZ $(cat "$D/READ_SEQ.done")"; exit 0; fi
  if [ -f "$D/READ_SEQ.json" ]; then
    n=$(grep -c '"step"' "$D/READ_SEQ.json" 2>/dev/null | head -1)
    [ "${n:-0}" != "$N0" ] && { echo "$(date -u +%FT%TZ) steps recorded: $n"; N0=${n:-0}; }
  fi
  c=$(powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'read_seq\.py' }).Count" | tr -d '\r ')
  if [ "$c" = "0" ]; then DEAD=$((DEAD+1)); else DEAD=0; fi
  if [ "$DEAD" -ge 2 ] && [ ! -f "$D/READ_SEQ.done" ]; then echo "$(date -u +%FT%TZ) ZZ READ SEQ DEAD ZZ no read_seq.py process, no done file"; exit 0; fi
  if [ "$(date +%s)" -ge "$END" ]; then echo "$(date -u +%FT%TZ) ZZ WATCH TIMEOUT 48h ZZ"; exit 0; fi
  sleep 300
done
