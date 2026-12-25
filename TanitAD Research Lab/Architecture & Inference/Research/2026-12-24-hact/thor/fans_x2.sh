#!/bin/bash
# HAct 2, data step for X on Thor, detached: the planner's 149 plans of the 57,814 further training scenes, their true scores and the scorer's extras. fans_x2.sh PROCESSES. Runs beside my own training chain (it borrows that chain's lock token)
# and takes the machine's lock itself once the chain has let go. Resumable (parts of 100 scenes per process slot); gives the machine back when YIELD or YIELD_X appears.
. /home/nvidia/hact/env.sh
W2=$H/work2; TREE=$(cat $H/TREE_NT); GO2=$H/GO_HACT2_20261225.txt; [ -s $GO2 ] || { echo ZZHACT2_NO_GO; exit 2; }
say() { echo "$(date -u +%FT%TZ) $*"; }
YX=$H/YIELD_X; [ -e $YX ] && { say "ZZH2_YIELD file is there"; exit 7; }
P=$(pgrep -f "^bash chain_h2.sh|bash .*chain_h2.sh" | head -n 1)
if [ -n "$P" ]; then T=$(cat /proc/$(pgrep -P $P -f run_h2.sh | head -n 1)/environ | tr '\0' '\n' | sed -n 's/^R10RL_GPU_LOCK_TOKEN=//p'); [ -n "$T" ] || { say ZZH2_FAIL_token; exit 3; }; export R10RL_GPU_LOCK_TOKEN=$T R7_GPU_LOCK=$W/gpu_token.lock; say "ZZH2_FANS start beside my training chain"
else gpu_take; say "ZZH2_FANS start (lock held)"; fi
one() { local s=x i=$1; mkdir -p $W2/ex/$s.$i
  HACT_EXTRAS_DIR=$W2/ex/$s.$i $PY $TREE/stack/scripts/hact_fan.py --probe-dir $SC --yield-file $YX --bridge-code /home/nvidia/r8ns/code/pkg/code --config $CFGV --ckpt $CK --road-plane $ROAD --arm R8_LEGAL --device cuda \
     --label-backend pdm --label-workers 3 --label-python $LPY --pdm-code-dir $H/pdm_tap --go-file $GO2 --out $W2/fan_sh/$s.$i \
     --inputs $NTT/inputs/a1_inputs.json.gz --bank1 $NTT/v2ep_a1 --bank1-kind v2ep --v2ep-manifest $NTT/MANIFEST_A1.jsonl --v2ep-rigs $NTT/RIGS_A1.json --logs-root $NTR/navsim_logs/trainval --metric-cache $MC \
     --tokens-file $W2/tokens_$s.$i.json --part-every 100 --exact-dedup >> $W2/log/fan_$s.$i.log 2>&1 9>&-; }
N=${1:-3}; for i in $(seq 0 $((N-1))); do one $i & done; wait
n=0; for i in $(seq 0 $((N-1))); do grep -q ZZHACT_FAN_DONE $W2/log/fan_x.$i.log && n=$((n+1)); done
[ $n = $N ] && { say ZZH2_FANS_DONE; exit 0; }
[ -e $YX ] && { say ZZH2_YIELD; exit 7; }; tail -n 3 $W2/log/fan_x.*.log; say "ZZH2_FAIL_fans x ($n of $N)"; exit 1
