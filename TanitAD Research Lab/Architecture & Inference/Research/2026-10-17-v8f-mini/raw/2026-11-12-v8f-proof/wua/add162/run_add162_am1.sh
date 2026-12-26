#!/usr/bin/env bash
# run_add162_am1.sh -- card ADD162 Amendment 1: arm U60-T2 (A1 + lead_gap permutation) under row 221's thread setting, then the card.
# Same commit gate as run_add162.sh (>= 5.5 GiB free commit before every heavy step). Markers ZZ162A-DONE / ZZ162A-STOP <step>.
set -u
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
P=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
D=F:/TanitAD-scratch/v8proof/wua/add162
LG=/c/Users/Admin/wua_work/add162/logs_am1
mkdir -p $LG
cd /c/Users/Admin
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
gate() {
  while :; do
    f=$(powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1024)" | tr -d '\r ')
    if [ -n "$f" ] && [ "$f" -ge 5632 ] 2>/dev/null; then echo "$(ts) gate open ${f} MiB: $1"; return 0; fi
    echo "$(ts) gate pause ${f} MiB: $1"; sleep 60
  done
}
stop() { echo "ZZ162A-STOP $1 $(ts)"; exit 1; }
echo "$(ts) start"
for s in 0 1 2; do
  gate "a1 u60r2 s$s"
  ( $P -I $D/a1_add162_am1.py a1 --arm u60 --seed $s > $LG/a1_u60r2_s$s.log 2>&1 || echo "a1 u60r2 s$s" >> $LG/stop.txt ) &
  sleep 60
done; wait
[ -f $LG/stop.txt ] && stop "a1_u60r2 $(tr '\n' ';' < $LG/stop.txt)"
echo "$(ts) a1 u60r2 done"
for s in 0 1 2; do
  gate "perm u60r2 s$s"
  ( $P -I $D/a1_add162_am1.py perm --arm u60 --seed $s --target lead_gap > $LG/perm_u60r2_s${s}_lead_gap.log 2>&1 || echo "perm u60r2 s$s" >> $LG/stop.txt ) &
  sleep 60
done; wait
[ -f $LG/stop.txt ] && stop "perm_u60r2 $(tr '\n' ';' < $LG/stop.txt)"
echo "$(ts) perm u60r2 done"
$P -I $D/a1_add162_am1.py card > $LG/card.log 2>&1 || stop card
echo "ZZ162A-DONE $(ts)"
