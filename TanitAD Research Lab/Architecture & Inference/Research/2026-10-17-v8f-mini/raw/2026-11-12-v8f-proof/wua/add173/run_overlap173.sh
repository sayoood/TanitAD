#!/bin/bash
# ADD173 overlap step: gate 6,144 MiB (max(5.5 GiB, need ESTIMATED 4 GB + 2 GB)), two consecutive open reads 60 s apart, then overlap173.py.
cd /f/TanitAD-scratch/v8proof/wua/add173
# Order (coordinator relaying the MM, ~19:40Z): wait for a line "step mint_T6_s1:" in the MM's T6 chain log (its gate mint needs ~10 GiB of
# commit for ~17 min), then a 20-min margin, then the memory gate.
until grep -q "step mint_T6_s1:" /c/Users/Admin/deepbank/t6_chain.out 2>/dev/null; do
  echo "$(date -u +%FT%TZ) waiting for the MM mint line"
  sleep 120
done
echo "$(date -u +%FT%TZ) MM mint line seen: $(grep "step mint_T6_s1:" /c/Users/Admin/deepbank/t6_chain.out | tail -1); 20-min margin"
sleep 1200
n=0
while true; do
  f=$(powershell -NoProfile -Command '[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)' | tr -d '\r')
  if [ "$f" -ge 6144 ]; then n=$((n+1)); else n=0; fi
  echo "$(date -u +%FT%TZ) gate read $f MiB (need 6144, open reads $n): overlap"
  [ "$n" -ge 2 ] && break
  sleep 60
done
echo "$(date -u +%FT%TZ) overlap start"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 /c/Users/Admin/venvs/tanitad/Scripts/python.exe -I overlap173.py 2>&1 | grep -v Warning
echo "ZZOVL-RC ${PIPESTATUS[0]} $(date -u +%FT%TZ)"
