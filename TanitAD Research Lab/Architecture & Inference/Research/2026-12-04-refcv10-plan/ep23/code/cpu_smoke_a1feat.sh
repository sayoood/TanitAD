#!/bin/bash
set -u
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH PYTHONPATH=/workspace/r8ns/x2x3kit/x2x3:$PYTHONPATH CUDA_VISIBLE_DEVICES=-1
A=/workspace/ep23/ep3; D=/workspace/ep23/out/cpu_smoke_a1feat; rm -rf $D; mkdir -p $D
$PY -c "import json; t=json.load(open('$A/tokens_train.json'))['tokens'][:3]; json.dump({'tokens':t},open('$D/t3.json','w'))"
$PY /workspace/ep23/code/ep3_a1_feats.py $P/code --pix $A/pix_train.npz --feat-out $D/f.npz -- --split navtrain --arms R8_LEGAL --inputs $SAMPLE_INP --bank1 $SAMPLE_BANK --bank1-kind navtest --logs-root $SAMPLE_LOGS --road-plane $ROAD --ckpt $A1RUN/ckpt_ema_12478.pt --config $CFG --ckpt-md5 0dcb5056cde01233cb43185d52cb0118 --label "CPU wiring test" --device cpu --precision auto --threads 3 --out $D --tokens-file $D/t3.json > $D/log.txt 2>&1
tail -n 4 $D/log.txt
$PY -c "
import numpy as np; z=np.load('$D/f.npz'); f=z['feat']; print(f.shape, f.dtype, float(np.abs(f).mean()), (np.abs(f).sum(-1)>0).sum(1))"
