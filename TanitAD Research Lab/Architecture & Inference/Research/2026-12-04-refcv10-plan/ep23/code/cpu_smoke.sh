#!/bin/bash
# cpu_smoke.sh <mode> : 2-token CPU wiring test of agent_oracle.py (NOT a measurement; fp32 CPU differs numerically from the CUDA rolls)
set -u
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH PYTHONPATH=/workspace/r8ns/x2x3kit/x2x3:$PYTHONPATH CUDA_VISIBLE_DEVICES=-1
MODE=$1; D=/workspace/ep23/out/cpu_smoke_$MODE; rm -rf $D; mkdir -p $D
$PY -c "import json; t=sorted(json.load(open('$X/prep/smoke20_tokens.json'))['tokens'])[:2]; json.dump({'tokens':t},open('$D/t2.json','w'))"
INP=$NT/inputs/navtest_inputs.json.gz; BANK=$NT/frame_bank; LOGS=$NT/nsdata/openscene/navsim_logs/test
$PY /workspace/ep23/code/agent_oracle.py $P/code --oracle $MODE --gt-npz /workspace/ep23/out/gt_agents_navtest.npz -- --split navtest --arms R8_LEGAL --inputs $INP --speed $SPEED --bank1 $BANK --bank1-kind navtest --logs-root $LOGS --road-plane $ROAD --ckpt $A1RUN/ckpt_ema_12478.pt --config $CFG --ckpt-md5 0dcb5056cde01233cb43185d52cb0118 --label "CPU wiring test" --device cpu --precision auto --threads 3 --out $D --tokens-file $D/t2.json > $D/log.txt 2>&1
tail -n 6 $D/log.txt; cat $D/oracle_tokens_$MODE.jsonl 2>/dev/null
