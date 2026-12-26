#!/bin/bash
# sim_fan.sh WORK PROCESSES: the planner's 149 plans of one prepared archive, their true scores and the scorer's extras (GPU). Beside my own training chain it borrows that chain's lock token; otherwise it takes the machine's lock.
. /home/nvidia/hact/env.sh; O=$1; K=${2:-3}; TREE=$(cat $H/TREE_NT); G=$H/GO_HACT2_20261225.txt; [ -s $G ] || { echo ZZSIM_NO_GO; exit 2; }; say() { echo "$(date -u +%FT%TZ) $*"; }
late() { local a s; a=$(pgrep -af "hact2_train.py.* --out $H/runs2/[A-Za-z0-9]+( |$)" | grep -oE "runs2/[A-Za-z0-9]+" | head -n 1); [ -n "$a" ] && [ -s $H/$a/metrics.jsonl ] || return 0; [ $(( $(date +%s) - $(stat -c %Y $H/$a/metrics.jsonl) )) -lt 900 ] || return 0; s=$(tail -n 1 $H/$a/metrics.jsonl | sed -E 's/.*"step": ([0-9]+).*/\1/'); [ "$s" -lt 50 ] || [ "$s" -gt $((5186 - 200)) ]; }
held() { pgrep -f "^bash /home/nvidia/hact/chain_sim.sh" > /dev/null && [ -n "$(pgrep -P $(pgrep -f "^bash /home/nvidia/hact/chain_sim.sh" | head -n 1) -f run_h2.sh)" ]; }      # that chain has the machine: only beside its training, never beside its gate or its reads
while held && late; do sleep 30; done
C=$(for q in $(pgrep -f "^bash /home/nvidia/hact/chain_(h2i|sim).sh"); do pgrep -P $q -f run_h2.sh; done | head -n 1)      # both may be there, one of them only waiting
if [ -n "$C" ]; then T=$(tr '\0' '\n' < /proc/$C/environ | sed -n 's/^R10RL_GPU_LOCK_TOKEN=//p'); [ -n "$T" ] || T=$(for q in $(pgrep -P $C); do tr '\0' '\n' < /proc/$q/environ 2>/dev/null | sed -n 's/^R10RL_GPU_LOCK_TOKEN=//p'; done | head -n 1); [ -n "$T" ] || { say ZZSIM_FAIL_token; exit 3; }; export R10RL_GPU_LOCK_TOKEN=$T R7_GPU_LOCK=$W/gpu_token.lock; say "ZZSIM_FANS beside my training"
else gpu_take; say "ZZSIM_FANS with the lock"; fi
mkdir -p $O/fan $O/ex $O/log
$PY - $O $K 9>&- <<'PY'
import json, sys
O, K = sys.argv[1], int(sys.argv[2]); t = json.load(open(O + "/data/openscene/sample.json"))["tokens"]
for i in range(K): json.dump({"tokens": t[i::K]}, open(f"{O}/tokens.{i}.json", "w"))
PY
one() { mkdir -p $O/ex/$1; HACT_EXTRAS_DIR=$O/ex/$1 $PY $TREE/stack/scripts/hact_fan.py --probe-dir $SC --yield-file ${YS:-$H/YIELD_SIM} --bridge-code /home/nvidia/r8ns/code/pkg/code --config $CFGV --ckpt $CK --road-plane $ROAD --arm R8_LEGAL --device cuda \
  --label-backend pdm --label-workers 3 --label-python $LPY --pdm-code-dir $H/pdm_tap --go-file $G --out $O/fan/$1 --inputs $O/inputs.json.gz --bank1 $O/bank --bank1-kind navtest --logs-root $O/data/openscene/navsim_logs/trainval --metric-cache $O/exp/metric_cache_sim \
  --tokens-file $O/tokens.$1.json --part-every 100 --exact-dedup > $O/log/fan.$1.log 2>&1 9>&-; }
for i in $(seq 0 $((K-1))); do one $i & done; wait; n=$(grep -l ZZHACT_FAN_DONE $O/log/fan.*.log 2>/dev/null | wc -l); [ $n = $K ] && { say "ZZSIM_FANS_DONE $(grep -h ZZHACT_FAN_DONE $O/log/fan.*.log | tr '\n' ' ' | cut -c1-200)"; exit 0; }; tail -n 4 $O/log/fan.*.log; say "ZZSIM_FAIL_fans ($n of $K)"; exit 1
