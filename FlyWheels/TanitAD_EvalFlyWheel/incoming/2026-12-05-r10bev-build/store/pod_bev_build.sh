#!/bin/bash
# MM 2026-12-06: refcv10 S2 R10-BEV navtrain label store (open item R10B-LABELS) on the shared A5000 pod, CPU only, nice 19, 2 workers.
# Code: the same stack export as the R10-WPS store (/workspace/r8ns/navtrain_full/wps/tree: e5ded368 + the landed make_loader
# frame_interval fix; files CRLF-converted, content md5-identical to the tip after stripping CR). Logs: the 1,310 sha256-verified navtrain
# logs. Token table: the trainer's token_table_nt.json (99,400 rows, md5 24005dd6...). Frame: planner (PREREG_R10BEV sec. 8 S3 (1)).
# Usage: pod_bev_build.sh   -> pilot (first 200 rows), then, ONLY if the pilot exits 0 with 0 failures, the full store.
set -u
W=/workspace/r8ns/navtrain_full/wps
O=/workspace/r8ns/navtrain_full/bev
N=/workspace/navsim-thor/src
LOGS=/workspace/r8ns/navtrain_full/navsim_logs/trainval
export PYTHONPATH=$W/tree/stack:$W/tree/stack/scripts:$N/navsim-v11:$N/nuplan-devkit OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUPLAN_MAPS_ROOT=/workspace/r8ns/navtest/nsdata/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0 PYTHONDONTWRITEBYTECODE=1
PY=/workspace/ruled/venv_bench/bin/python
TT=$W/token_table_nt.json
mkdir -p $O
ST=$O/r10_bev_navtrain.STATUS
run(){  # $1 tag, $2 out, $3.. extra args
  local tag=$1 out=$2; shift 2
  local t0=$(date +%s)
  nice -n 19 $PY $W/tree/stack/scripts/build_r10_bev_labels.py --token-table $TT --logs-dir $LOGS --maps-root $NUPLAN_MAPS_ROOT \
    --out $out --frame planner --now-row 9 --workers 2 --allow-failures 0 "$@" > $out.log 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) $tag rc=$rc wall_s=$(( $(date +%s) - t0 )) md5=$(md5sum < $out 2>/dev/null | cut -c1-32)" >> $ST
  return $rc
}
echo "$(date -u +%FT%TZ) START pilot" > $ST
if run pilot $O/bev_pilot.npz --limit 200; then
  echo "$(date -u +%FT%TZ) START full" >> $ST
  run full $O/r10_bev_navtrain.npz; rc=$?
else
  rc=9; echo "$(date -u +%FT%TZ) pilot failed: full NOT started" >> $ST
fi
echo "$(date -u +%FT%TZ) END rc=$rc" >> $ST
