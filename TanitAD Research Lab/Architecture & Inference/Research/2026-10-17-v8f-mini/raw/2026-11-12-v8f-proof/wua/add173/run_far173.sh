#!/bin/bash
# ADD173 stage 1, FAR-DEP-8x20 on the dev box (card section 10): rows (crop170.py --rows, unedited; re-creates C:/Users/Admin/wua_work/add170/ROWS_*.npz),
# then train173.py --arm FAR-DEP-8x20, then --assemble. Each step: gate 5,632 MiB (max(5.5 GiB, 2,579 MiB ADD171 FAR-DEP peak + 2 GB)), two open reads 60 s apart.
cd /f/TanitAD-scratch/v8proof/wua/add173
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
mkdir -p /c/Users/Admin/wua_work/add173/logs
gate() {
  n=0
  while true; do
    f=$(powershell -NoProfile -Command '[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)' | tr -d '\r')
    if [ "$f" -ge 5632 ]; then n=$((n+1)); else n=0; fi
    echo "$(date -u +%FT%TZ) gate read $f MiB (need 5632, open reads $n): $1"
    [ "$n" -ge 2 ] && return
    sleep 60
  done
}
step() {  # name, command...
  local s=$1; shift; gate "$s"; echo "$(date -u +%FT%TZ) $s start"
  PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 "$@" > "/c/Users/Admin/wua_work/add173/logs/$s.log" 2>&1; rc=$?
  grep -v Warning "/c/Users/Admin/wua_work/add173/logs/$s.log" | tail -4
  echo "$(date -u +%FT%TZ) $s rc $rc"; [ $rc -eq 0 ] || { echo "ZZ173-STOP $s"; exit 1; }
}
step rows $PY -I /f/TanitAD-scratch/v8proof/wua/add170/crop170.py --rows
step arm_FAR-DEP-8x20 $PY -I train173.py --arm FAR-DEP-8x20
step assemble_s1_far $PY -I train173.py --assemble
echo "ZZ173-FAR-DONE $(date -u +%FT%TZ)"
