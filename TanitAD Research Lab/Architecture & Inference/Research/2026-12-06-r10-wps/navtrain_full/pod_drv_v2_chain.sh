#!/bin/bash
# drv-v2 chain (CPU only, nice 19, ONE builder/comparison process at a time; the builder uses 2 workers only in step 3). Detached; status in $V/CHAIN.STATUS.
#   1 sample store (the 2,089 pre-registered tokens)  2 pre-registered parity run (PDM_PARITY_V2.md)  3 full navtrain rebuild -> r10_wps_navtrain_v2.zip  4 control (f)
set -u
W=/workspace/r8ns/navtrain_full/wps
V=/workspace/r8ns/navtrain_full/wps_parity/v2
N=/workspace/navsim-thor/src
LOGS=/workspace/r8ns/navtrain_full/navsim_logs/trainval
export PYTHONPATH=$W/tree2/stack:$W/tree2/stack/scripts:$N/navsim-v11:$N/nuplan-devkit OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUPLAN_MAPS_ROOT=/workspace/r8ns/navtest/nsdata/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0 PYTHONDONTWRITEBYTECODE=1
PY=/workspace/ruled/venv_bench/bin/python
ST=$V/CHAIN.STATUS
log() { echo "$(date -u +%FT%TZ) $*" >> $ST; }
log START
t0=$(date +%s)
nice -n 19 $PY $W/tree2/stack/scripts/build_r10_wps_labels.py --token-table $V/token_table_v2.json --logs-dir $LOGS --maps-root $NUPLAN_MAPS_ROOT --out $V/wps_v2_sample.zip --workers 1 --allow-failures 0 > $V/mini_build.log 2>&1
rc=$?; log "STEP1 sample build rc=$rc wall_s=$(( $(date +%s) - t0 ))"
[ $rc -eq 0 ] || { log "ABORT after step 1"; exit 1; }
t1=$(date +%s)
nice -n 19 $PY $V/pdm_parity_v2.py --store $V/wps_v2_sample.zip --out $V/pdm_parity_v2.json > $V/parity.log 2>&1
rc=$?; log "STEP2 parity rc=$rc wall_s=$(( $(date +%s) - t1 ))"
OUT=$W/r10_wps_navtrain_v2.zip
t2=$(date +%s)
echo "$(date -u +%FT%TZ) START full" > $OUT.STATUS
nice -n 19 $PY $W/tree2/stack/scripts/build_r10_wps_labels.py --token-table $W/token_table_nt.json --logs-dir $LOGS --maps-root $NUPLAN_MAPS_ROOT --out $OUT --workers 2 --allow-failures 0 > $OUT.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) END rc=$rc wall_s=$(( $(date +%s) - t2 ))" >> $OUT.STATUS
log "STEP3 full build rc=$rc wall_s=$(( $(date +%s) - t2 ))"
[ $rc -eq 0 ] || { log "ABORT after step 3"; exit 1; }
$PY $V/ctl_f_identity.py $V/wps_v2_sample.zip $OUT $V/ctl_f.json > $V/ctl_f.log 2>&1
log "STEP4 control f rc=$?"
log DONE
