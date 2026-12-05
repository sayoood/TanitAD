#!/usr/bin/env bash
# run_add163.sh -- card ADD163 end to end on the dev-box CPU at row 221's thread setting (2): pool, A1 (one job at a time), permutation on lead_gap
# then lead_present (at most two seeds at once, 60 s apart), card. Every heavy step waits for >= 5.5 GiB free commit. Markers ZZ163-DONE / ZZ163-STOP <step>.
set -u
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
P=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
D=F:/TanitAD-scratch/v8proof/wua/add163
LG=/c/Users/Admin/wua_work/add163/logs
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
stop() { echo "ZZ163-STOP $1 $(ts)"; exit 1; }
echo "$(ts) start"
gate "pool"
$P -I $D/pool.py > $LG/pool.log 2>&1 || stop pool
echo "$(ts) pool done"
for s in 0 1 2; do
  gate "a1 pool s$s"
  $P -I $D/a1_add163.py a1 --seed $s > $LG/a1_pool_s$s.log 2>&1 || stop "a1_pool_s$s"
  echo "$(ts) a1 pool s$s done"
done
pj() { $P -I $D/a1_add163.py perm --seed $1 --target lead_gap > $LG/perm_pool_s$1_lead_gap.log 2>&1 \
  && $P -I $D/a1_add163.py perm --seed $1 --target lead_present > $LG/perm_pool_s$1_lead_present.log 2>&1 || echo "perm pool s$1" >> $LG/stop.txt; }
gate "perm pool s0"; pj 0 & sleep 60
gate "perm pool s1"; pj 1 & wait
gate "perm pool s2"; pj 2
[ -f $LG/stop.txt ] && stop "perm_pool $(tr '\n' ';' < $LG/stop.txt)"
echo "$(ts) perm pool done"
$P -I $D/a1_add163.py card > $LG/card.log 2>&1 || stop card
echo "ZZ163-DONE $(ts)"
