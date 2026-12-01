#!/usr/bin/env bash
# run_add168.sh -- card ADD168: wait for free commit >= 5.5 GiB (max(5.5 GiB, need 1.5 GB + 2 GB)), then run camres.py once. Markers ZZ168-DONE / ZZ168-STOP.
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
D=/f/TanitAD-scratch/v8proof/wua/add168
OUT=/c/Users/Admin/wua_work/add168
mkdir -p "$OUT"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(ts) start"
while true; do
  fm=$(powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB)" | tr -d '\r')
  if [ -n "$fm" ] && [ "$fm" -ge 5632 ]; then echo "$(ts) gate open $fm MiB"; break; fi
  echo "$(ts) gate pause $fm MiB"; sleep 60
done
"$PY" -I "$D/camres.py" --out C:/Users/Admin/wua_work/add168 > "$OUT/camres.log" 2>&1
rc=$?
cat "$OUT/camres.log"
if [ $rc -eq 0 ]; then echo "ZZ168-DONE $(ts)"; else echo "ZZ168-STOP rc $rc $(ts)"; fi
