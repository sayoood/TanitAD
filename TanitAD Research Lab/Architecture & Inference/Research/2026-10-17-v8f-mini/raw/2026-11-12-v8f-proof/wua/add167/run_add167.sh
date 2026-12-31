#!/usr/bin/env bash
# run_add167.sh -- card ADD167 end to end on the dev-box CPU at 2 threads: a noise-label smoke (reads no target), kS before, then one
# mlp167.py unit per arm and seed (at most two at once, 60 s apart, each gated on >= 5.5 GiB free commit), kS after, card167.py.
# Markers ZZ167-DONE / ZZ167-STOP <step>.
set -u
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
P=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
D=F:/TanitAD-scratch/v8proof/wua/add167
LG=/c/Users/Admin/wua_work/add167/logs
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
stop() { echo "ZZ167-STOP $1 $(ts)"; exit 1; }
unit() {  # $1 arm, $2 seed
  $P -I $D/mlp167.py --arm $1 --seed $2 > $LG/mlp_$1_s$2.log 2>&1 \
    && echo "$(ts) unit $1 s$2 done" || echo "$1 s$2" >> $LG/stop.txt
}
echo "$(ts) start"
gate "smoke EVAL-FAR s0"
$P -I $D/mlp167.py --arm EVAL-FAR --seed 0 --smoke > $LG/smoke_EVAL-FAR.log 2>&1 || stop smoke_EVAL-FAR
gate "smoke EVAL-NEAR s0"
$P -I $D/mlp167.py --arm EVAL-NEAR --seed 0 --smoke > $LG/smoke_EVAL-NEAR.log 2>&1 || stop smoke_EVAL-NEAR
echo "$(ts) smoke done"
$P -I $D/ctl167.py before > $LG/ks_before.log 2>&1 || stop ks_before
for u in POOL-MID:0 POOL-MID:1 POOL-MID:2 EVAL-MID:0 EVAL-MID:1 EVAL-MID:2 EVAL-FAR:0 EVAL-FAR:1 EVAL-FAR:2 EVAL-NEAR:0 EVAL-NEAR:1 EVAL-NEAR:2 POOL-NEAR:0 POOL-NEAR:1 POOL-NEAR:2; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  gate "unit ${u%%:*} s${u##*:}"
  unit "${u%%:*}" "${u##*:}" &
  sleep 60
done
wait
[ -f $LG/stop.txt ] && stop "units $(tr '\n' ';' < $LG/stop.txt)"
echo "$(ts) units done"
$P -I $D/ctl167.py after > $LG/ks_after.log 2>&1 || stop ks_after
$P -I $D/card167.py > $LG/card.log 2>&1 || stop card
echo "ZZ167-DONE $(ts)"
