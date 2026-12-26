#!/bin/bash
# ep3_a1_unit.sh <train|test> -- one GPU unit: A1 trunk features (encoder only) for the E-P3 token set.  Called under the shared flock by pod_ep3.sh.
set -u
S=$1; EK=/workspace/ep23/code; A=/workspace/ep23/ep3
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH PYTHONPATH=/workspace/r8ns/x2x3kit/x2x3:$PYTHONPATH
CK=$A1RUN/ckpt_ema_12478.pt; MD5=0dcb5056cde01233cb43185d52cb0118
if [ $S = train ]; then INP=$SAMPLE_INP; BANK=$SAMPLE_BANK; LOGS=$SAMPLE_LOGS; SPL=navtrain; SP=""; else INP=$NT/inputs/navtest_inputs.json.gz; BANK=$NT/frame_bank; LOGS=$NT/nsdata/openscene/navsim_logs/test; SPL=navtest; SP="--speed $SPEED"; fi
rm -rf $A/a1_bridge_$S; mkdir -p $A/a1_bridge_$S; export R7_GPU_LOCK=$A/a1_bridge_$S/gpu_token.lock
TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('ep3-a1-$S',0,log=lambda m:None) or 'NONE')"); [ "$TOK" != NONE ] || exit 14
$PY $EK/ep3_a1_feats.py $P/code --pix $A/pix_$S.npz --feat-out $A/a1feat_$S.npz -- --split $SPL --arms R8_LEGAL --inputs $INP $SP --bank1 $BANK --bank1-kind navtest --logs-root $LOGS --road-plane $ROAD --ckpt $CK --config $CFG --ckpt-md5 $MD5 --label "E-P3 A1 trunk features ($S); decoder not run" --device cuda --precision auto --threads 6 --out $A/a1_bridge_$S --tokens-file $A/tokens_$S.json --gpu-lock-token $TOK > $A/a1feats_$S.log 2>&1
rc=$?; $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')"; exit $rc
