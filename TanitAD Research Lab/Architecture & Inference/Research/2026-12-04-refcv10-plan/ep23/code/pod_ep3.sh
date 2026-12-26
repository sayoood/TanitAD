#!/bin/bash
# pod_ep3.sh -- E-P3 chain on the shared pod.  CPU stages (labels, pixel projection) -> GPU unit 1 (A1 trunk features, encoder only) -> GPU unit 2 (DINOv3-L features) -> probe (CPU).
# GPU units are each < 1 h, each under /workspace/locks/gpu.lock (flock -o) and refuse/yield to PRIORITY_refcv9.  Markers in $M.  Outputs under /workspace/ep23/ep3.
set -u
EK=/workspace/ep23/code; A=/workspace/ep23/ep3; M=$A/markers; mkdir -p $M
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH PYTHONPATH=/workspace/r8ns/x2x3kit/x2x3:$PYTHONPATH
NV_PY=/home/nvidia/venvs/navsim-cpu/bin/python; NV_PP=/home/nvidia/navsim-thor/src/navsim-v11:/home/nvidia/navsim-thor/code/stubs
REFE=/workspace/r8ns/x2x3kit/fanhead/refe; PREP=$X/prep
INP_TR=$SAMPLE_INP; BANK_TR=$SAMPLE_BANK; LOGS_TR=$SAMPLE_LOGS; MC_TR=$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample
INP_TE=$NT/inputs/navtest_inputs.json.gz; BANK_TE=$NT/frame_bank; LOGS_TE=$NT/nsdata/openscene/navsim_logs/test; MC_TE=$NT/nsexp/w3_navtest_v1/metric_cache_navtest
echo "pod_ep3 start $(date -u +%FT%TZ)"
# token sets: train = the 2,089-token navtrain sample; test = navtest, every 2nd token of the sorted list (6,073)
[ -s $A/tokens_train.json ] || $PY -c "
import json,gzip
s=sorted(json.load(open('$SAMPLE'))['tokens']); json.dump({'tokens':s},open('$A/tokens_train.json','w'))
t=sorted(json.load(gzip.open('$INP_TE','rt'))['tokens'])[::2]; json.dump({'tokens':t},open('$A/tokens_test.json','w')); print(len(s),len(t))"
roll_gpu() {  # roll_gpu <marker> <cmd...> : run a GPU command under the shared flock, yield on PRIORITY, retry
  local mk=$1; shift; local n=0
  while [ $n -lt 8 ]; do
    [ -e /workspace/locks/PRIORITY_refcv9 ] && { sleep 180; continue; }
    flock -o /workspace/locks/gpu.lock bash -c '[ ! -e /workspace/locks/PRIORITY_refcv9 ] && [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && exec "$@"' _ "$@"
    rc=$?; [ $rc = 0 ] && return 0
    echo "gpu cmd $mk rc=$rc attempt $n"; n=$((n+1)); sleep 60
  done; return 1
}
for S in train test; do
  if [ $S = train ]; then INP=$INP_TR; BANK=$BANK_TR; LOGS=$LOGS_TR; MC=$MC_TR; SPL=navtrain; else INP=$INP_TE; BANK=$BANK_TE; LOGS=$LOGS_TE; MC=$MC_TE; SPL=navtest; fi
  [ -e $M/labels_$S.done ] || { nice -n 10 env PYTHONPATH=$NV_PP OMP_NUM_THREADS=1 $NV_PY $EK/ep3_labels.py --inputs $INP --tokens-file $A/tokens_$S.json --cache-dir $MC --refe-dir $REFE --out $A/labels_$S.npz > $A/labels_$S.log 2>&1; grep -qE "ZZLABELS .*\"n_ok\": [1-9]" $A/labels_$S.log || { echo ZZFAIL_labels_$S; tail -n 5 $A/labels_$S.log; exit 30; }; date -Is > $M/labels_$S.done; grep ZZLABELS $A/labels_$S.log; }
  [ -e $M/proj_$S.done ] || { nice -n 10 $PY $EK/ep3_proj.py --labels $A/labels_$S.npz --inputs $INP --logs-root $LOGS --road-plane $ROAD --out $A/pix_$S.npz --pkg-code $P/code > $A/proj_$S.log 2>&1; grep -q ZZPROJ $A/proj_$S.log || { echo ZZFAIL_proj_$S; tail -n 5 $A/proj_$S.log; exit 31; }; date -Is > $M/proj_$S.done; grep ZZPROJ $A/proj_$S.log; }
done
for S in train test; do
  [ -e $M/a1feat_$S.done ] || { roll_gpu a1_$S bash $EK/ep3_a1_unit.sh $S; grep -q ZZA1FEATS $A/a1feats_$S.log || { echo ZZFAIL_a1feat_$S; tail -n 5 $A/a1feats_$S.log; exit 32; }; date -Is > $M/a1feat_$S.done; grep ZZA1FEATS $A/a1feats_$S.log; }
done
for S in train test; do
  if [ $S = train ]; then BANK=$BANK_TR; else BANK=$BANK_TE; fi
  [ -e $M/dino_$S.done ] || { roll_gpu dino_$S /workspace/refe/venv/bin/python $EK/ep3_dino_feats.py --pix $A/pix_$S.npz --bank $BANK --out $A/dinofeat_$S.npz > $A/dino_$S.log 2>&1; grep -q ZZDINOFEATS $A/dino_$S.log || { echo ZZFAIL_dino_$S; tail -n 5 $A/dino_$S.log; exit 33; }; date -Is > $M/dino_$S.done; grep ZZDINOFEATS $A/dino_$S.log; }
done
nice -n 10 $PY $EK/ep3_probe.py $A $A/EP3_RESULT.json $INP_TE > $A/probe.log 2>&1; tail -n 3 $A/probe.log
echo "ZZEP3_ALL_DONE $(date -u +%FT%TZ)"; date -Is > $M/all.done
