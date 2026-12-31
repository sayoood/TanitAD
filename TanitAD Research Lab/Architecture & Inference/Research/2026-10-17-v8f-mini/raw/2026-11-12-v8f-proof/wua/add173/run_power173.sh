#!/bin/bash
# ADD173 sizing step: gate 5,632 MiB (max(5.5 GiB, need ~1.5 GB + 2 GB)), two consecutive open reads 60 s apart, then power173.py.
cd /f/TanitAD-scratch/v8proof/wua/add173
n=0
while true; do
  f=$(powershell -NoProfile -Command '[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)' | tr -d '\r')
  if [ "$f" -ge 5632 ]; then n=$((n+1)); else n=0; fi
  echo "$(date -u +%FT%TZ) gate read $f MiB (need 5632, open reads $n): power"
  [ "$n" -ge 2 ] && break
  sleep 60
done
echo "$(date -u +%FT%TZ) power start"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 /c/Users/Admin/venvs/tanitad/Scripts/python.exe -I power173.py 2>&1 | grep -v Warning
echo "ZZPOWER-RC ${PIPESTATUS[0]} $(date -u +%FT%TZ)"
