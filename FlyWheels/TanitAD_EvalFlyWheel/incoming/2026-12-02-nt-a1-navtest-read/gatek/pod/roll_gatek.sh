#!/bin/bash
# roll_gatek.sh <TAG> <CKPT> <ARMS comma list> <K|plain> [TOKENS_FILE]
#   E-GATE-K (PREREG_A1_GATE_SCALE.md sha256 d449a8fb...).  A copy of x2x3_roll_sample.sh (same K0 cuda controls -> --exact-dedup decision, GPU flock
#   protocol, GPU lock token, flags, config, post-gate) with ONE change: the bridge is called through gate_scale.py (--gate-scale K, mandatory) instead of
#   r8ns_bridge_wrap.py.  K = plain keeps the UNEDITED r8ns_bridge_wrap.py call (the G2 identity reference roll; no gate record).  TOKENS_FILE defaults
#   to the registered sample ($SAMPLE, 2,089 tokens); the manifest row count is asserted against the file, not a constant.
#   Output goes where x2x3_score_sample.sh expects it:  $X23/sample/<TAG>/bridge/{seam_<ARM>.npz, rows_<ARM>.jsonl, gatek_record.json (K numeric), READY_<ARM>}.
#   Markers: ZZGROLLED_<TAG>_<ARM> | ZZGKREC_PASS (K numeric: the G1 record of the roll) | ZZREFUSE_<why>.
#   nohup setsid bash roll_gatek.sh gk2 $A1RUN/ckpt_ema_12478.pt R8_LEGAL,R8_LEGAL_s1 2 > roll_gk2.out 2>&1 < /dev/null &
set -u
GKK=${GKK:-/workspace/r8ns/x2x3kit/gatek}                            # where gate_scale.py / gatek_read.py live on the pod
. ${X2X3ENV:-/workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh}      # X2X3ENV: test seam only (tests/test_roll_gatek_e2e.py)
x2x3_gpu_protocol "$0" "$@"
TAG=${1:?tag}; CK=${2:?ckpt}; ARMS=${3:?arms}; K=${4:?K numeric or plain}; TOKF=${5:-$SAMPLE}
if [ "$K" = plain ]; then WRAP="$T/r8ns_bridge_wrap.py $P/code --"
elif [ "$($PY -c "import sys; k=float(sys.argv[1]); assert k>0 and k==k and k!=float('inf'); print('ok')" "$K" 2>/dev/null)" = ok ]; then
  WRAP="$GKK/gate_scale.py $P/code --gate-scale $K --expect-layers 4 --"
else echo "ZZREFUSE_bad_K '$K'"; exit 9; fi
[ -s "$CK" ] || { echo ZZREFUSE_no_ckpt; exit 13; }
[ "$K" = plain ] || [ -s "$GKK/gate_scale.py" ] || { echo ZZREFUSE_no_gate_scale_py; exit 13; }
GKD=$X23/gatek; D=$X23/sample/$TAG; mkdir -p $D/bridge $GKD; cd $D
export R7_GPU_LOCK=$D/gatek_gpu_token.lock
MD5=$(md5sum $CK | cut -c1-32)
EXP=$($PY -c "import json,sys; print(len(json.load(open('$TOKF'))['tokens']))")
# K0 cuda controls: one per checkpoint, reused across the smoke and full rolls (it only decides --exact-dedup)
CC=$GKD/cuda_controls_$MD5.json
if [ ! -s $CC ]; then
  R8_TEST_CKPT=$CK R8_TEST_CONFIG=$CFG R8_TEST_DEVICE=cuda $PY $T/r8ns_cuda_controls.py $P $CC > $D/cuda_controls.log 2>&1
fi
[ "$($PY -c "import json;print(json.load(open('$CC')).get('K0_pass'))")" = True ] || { echo "ZZREFUSE_K0_$TAG"; exit 13; }
DEDUP=""; [ "$($PY -c "import json;print(json.load(open('$CC')).get('KD_pass'))")" = True ] && DEDUP="--exact-dedup"
TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('gatek-$TAG',0,log=lambda m:None) or 'NONE')")
[ "$TOK" != NONE ] || { echo "ZZREFUSE_token_$TAG"; exit 14; }
$PY $WRAP --split navtrain --arms $ARMS --inputs $SAMPLE_INP --bank1 $SAMPLE_BANK \
    --bank1-kind navtest --logs-root $SAMPLE_LOGS --road-plane $ROAD --ckpt $CK --config $CFG --ckpt-md5 $MD5 \
    --label "E-GATE-K roll, $TAG, k=$K (navtrain sample; never a navtest number)" --device cuda \
    --precision auto --threads 6 --out $D/bridge --tokens-file $TOKF --gpu-lock-token $TOK $DEDUP > $D/bridge.log 2>&1
$PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')"
if [ "$K" != plain ]; then
  [ -s $D/bridge/gatek_record.json ] || { echo "ZZREFUSE_no_gatek_record_$TAG"; exit 17; }
  $PY $GKK/gate_scale.py --check-record $D/bridge/gatek_record.json --gate-scale $K --expect-layers 4 | tee $D/gatek_record_check.out | grep -q '^ZZGKREC_PASS' \
    || { echo "ZZREFUSE_G1_record_$TAG"; exit 17; }
  echo "ZZGKREC_PASS $TAG k=$K"
fi
for A in ${ARMS//,/ }; do
  $PY -c "
import json, os, sys
d, arm, exp = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = json.load(open(os.path.join(d, 'seam_%s.manifest.json' % arm)))
assert m.get('partial') is False and m.get('n_cv_standin_rows', 0) == 0 and m.get('n_missing', 1) == 0 and m.get('n_rows') == exp, m
" $D/bridge $A $EXP || { echo "ZZREFUSE_post_gate_${TAG}_$A"; exit 17; }
  touch $D/bridge/READY_$A; echo "ZZGROLLED_${TAG}_$A"
done
