#!/usr/bin/env bash
# run_add164.sh -- card ADD164 end to end on the dev-box CPU at 2 threads: binned labels (kN1, kN4 before), then per arm and seed A1 followed by
# the lead_gap permutation, at most two such units at once, 60 s apart; kN4 after; card. Every heavy step waits for >= 5.5 GiB free commit.
# Markers ZZ164-DONE / ZZ164-STOP <step>.
set -u
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
P=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
D=F:/TanitAD-scratch/v8proof/wua/add164
LG=/c/Users/Admin/wua_work/add164/logs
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
stop() { echo "ZZ164-STOP $1 $(ts)"; exit 1; }
unit() {  # $1 arm, $2 seed
  $P -I $D/a1_add164.py a1 --arm $1 --seed $2 > $LG/a1_$1_s$2.log 2>&1 \
    && $P -I $D/a1_add164.py perm --arm $1 --seed $2 > $LG/perm_$1_s$2.log 2>&1 \
    && echo "$(ts) unit $1 s$2 done" || echo "$1 s$2" >> $LG/stop.txt
}
echo "$(ts) start"
gate "bins"
$P -I $D/bins.py > $LG/bins.log 2>&1 || stop bins
echo "$(ts) bins done"
for u in POOL-NEAR:0 POOL-NEAR:1 POOL-NEAR:2 POOL-MID:0 POOL-MID:1 POOL-MID:2 EVAL-NEAR:0 EVAL-NEAR:1 EVAL-NEAR:2 EVAL-MID:0 EVAL-MID:1 EVAL-MID:2 EVAL-FAR:0 EVAL-FAR:1 EVAL-FAR:2; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  gate "unit ${u%%:*} s${u##*:}"
  unit "${u%%:*}" "${u##*:}" &
  sleep 60
done
wait
[ -f $LG/stop.txt ] && stop "units $(tr '\n' ';' < $LG/stop.txt)"
echo "$(ts) units done"
$P -I $D/bins.py --kn4-only > $LG/kn4_after.log 2>&1 || stop kn4_after
$P -I $D/a1_add164.py card > $LG/card.log 2>&1 || stop card
echo "ZZ164-DONE $(ts)"
