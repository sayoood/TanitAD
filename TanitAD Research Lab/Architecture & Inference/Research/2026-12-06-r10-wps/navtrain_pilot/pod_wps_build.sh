#!/bin/bash
# MM 2026-12-06: refcv10 P1 R10-WPS full navtrain label store on the shared A5000 pod (CPU only, nice 19). Code = stack export of e5ded368.
# Usage: pod_wps_build.sh pilot|full
#   pilot: the first 200 token-table rows whose log has already arrived (env + fidelity check: ego path ~1 drivable, ~0 occupied)
#   full : all 99,400 rows of the trainer's token_table_nt.json (md5 24005dd6...), after the log copy verified all_match
set -u
MODE=$1
W=/workspace/r8ns/navtrain_full/wps
N=/workspace/navsim-thor/src
LOGS=/workspace/r8ns/navtrain_full/navsim_logs/trainval
export PYTHONPATH=$W/tree/stack:$W/tree/stack/scripts:$N/navsim-v11:$N/nuplan-devkit OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUPLAN_MAPS_ROOT=/workspace/r8ns/navtest/nsdata/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0 PYTHONDONTWRITEBYTECODE=1
PY=/workspace/ruled/venv_bench/bin/python
TT=$W/token_table_nt.json
if [ "$MODE" = pilot ]; then
  $PY -c "
import json, os
d = json.load(open('$TT')); rows = [r for r in d['rows'] if os.path.exists('$LOGS/' + r['log_name'] + '.pkl')][:200]
d['rows'] = rows; json.dump(d, open('$W/token_table_pilot.json', 'w')); print('pilot rows', len(rows))
" > $W/pilot_rows.log 2>&1
  TT=$W/token_table_pilot.json; OUT=$W/wps_pilot.zip; EXTRA="--workers 2 --allow-failures 0"
else
  OUT=$W/r10_wps_navtrain.zip; EXTRA="--workers 3 --allow-failures 0"
fi
echo "$(date -u +%FT%TZ) START $MODE" > $OUT.STATUS
t0=$(date +%s)
nice -n 19 $PY $W/tree/stack/scripts/build_r10_wps_labels.py --token-table $TT --logs-dir $LOGS --maps-root $NUPLAN_MAPS_ROOT --out $OUT $EXTRA > $OUT.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) END rc=$rc wall_s=$(( $(date +%s) - t0 ))" >> $OUT.STATUS
