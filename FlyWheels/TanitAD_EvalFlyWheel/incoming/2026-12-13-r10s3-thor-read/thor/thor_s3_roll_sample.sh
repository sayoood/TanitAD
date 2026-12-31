#!/bin/bash
# DERIVED FOR THE S3 READS ON THOR by code/build_thor_s3_scripts.py from 2026-12-06-a1xc-read/pod/a1xc_roll_sample.sh (git blob 862d7cda0b7f18c5af0a8985b3904df720f8f2a7; named, counted edits; see EDITS there). Do not hand-edit.
# The source text below is kept as it was except those edits; remaining mentions of the pod / B_POD / R10-BEV / A1 in comments are history, not behaviour.
# DERIVED FOR A1X-C by code/build_kit_scripts.py from A1's code/x2x3_roll_sample.sh (named edits only; see the EDITS table there). Do not hand-edit.
# x2x3_roll_sample.sh <TAG> <CKPT> <ARMS comma list>  -- GPU rolls of ONE checkpoint on the registered navtrain sample (2,089 tokens).
# A copy of nt_k0_bridge.sh's roll() (same wrapper, flags, config, post-gate) with the checkpoint, tag and arms as arguments.  Output:
#   $X23/sample/<TAG>/bridge/seam_<ARM>.npz (+ READY_<ARM>).   Markers: ZZWROLLED_<TAG>_<ARM> / ZZREFUSE_<why>.
#   e.g.  nohup setsid bash x2x3_roll_sample.sh ema1560 $A1RUN/ckpt_ema_1560.pt R8_LEGAL,R8_LEGAL_s1 > roll_ema1560.out 2>&1 < /dev/null &
set -u
. "$(dirname "$0")/thor_env.sh"
[ -n "${X2X3_MUTATION:-}" ] && export R8_MUTATION=$X2X3_MUTATION   # K5 clause 2 only (e.g. wrong_token); env.sh unsets it otherwise
[ -n "${THOR_TSEED:-}" ] || { echo ZZREFUSE_no_thor_job; exit 9; }   # only the S3 sample runner calls this (it exports the job)
x2x3_gpu_protocol "$0" "$@"
TAG=${1:?tag}; CK=${2:?ckpt}; ARMS=${3:?arms}
[ -s "$CK" ] || { echo ZZREFUSE_no_ckpt; exit 13; }
export R7_GPU_LOCK=$X23/sample/$TAG/x2x3_gpu_token.lock
D=$X23/sample/$TAG; mkdir -p $D/bridge; cd $D
MD5=$(md5sum $CK | cut -c1-32)
R8_TEST_CKPT=$CK R8_TEST_CONFIG=$CFG R8_TEST_DEVICE=cuda $PY $T/r8ns_cuda_controls.py $P $D/cuda_controls.json > $D/cuda_controls.log 2>&1
[ "$($PY -c "import json;print(json.load(open('$D/cuda_controls.json')).get('K0_pass'))")" = True ] || { echo "ZZREFUSE_K0_$TAG"; exit 13; }
DEDUP=""; [ "$($PY -c "import json;print(json.load(open('$D/cuda_controls.json')).get('KD_pass'))")" = True ] && DEDUP="--exact-dedup"
TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('x2x3-$TAG',0,log=lambda m:None) or 'NONE')")
[ "$TOK" != NONE ] || { echo "ZZREFUSE_token_$TAG"; exit 14; }
$PY $T/r8ns_bridge_wrap.py $P/code -- --split navtrain --arms $ARMS --inputs $SAMPLE_INP --bank1 $SAMPLE_BANK \
    --bank1-kind navtest --logs-root $SAMPLE_LOGS --road-plane $ROAD --ckpt $CK --config $CFG --ckpt-md5 $MD5 \
    --label "H-NT-DECIDE-1 selection/control roll, $TAG (navtrain sample; never a navtest number)" --device cuda \
    --precision auto --threads 6 --out $D/bridge --tokens-file $SAMPLE --gpu-lock-token $TOK $DEDUP > $D/bridge.log 2>&1
$PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')"
for A in ${ARMS//,/ }; do
  $PY - $D/bridge $A <<'PYEOF' || { echo "ZZREFUSE_post_gate_${TAG}_$A"; exit 17; }
import json, os, sys
m = json.load(open(os.path.join(sys.argv[1], f"seam_{sys.argv[2]}.manifest.json")))
assert m.get("partial") is False and m.get("n_cv_standin_rows", 0) == 0 and m.get("n_missing", 1) == 0 and m.get("n_rows") == 2089, m
PYEOF
  touch $D/bridge/READY_$A; echo "ZZWROLLED_${TAG}_$A"
done
