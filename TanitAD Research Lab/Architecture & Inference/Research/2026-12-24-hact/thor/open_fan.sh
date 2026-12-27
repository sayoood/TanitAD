#!/bin/bash
# open_fan.sh WORK PROCESSES: the planner's 149 plans of one prepared archive of recorded moments, their true scores and the scorer's extras (GPU), always alone under the machine's lock. The planner call is sim_fan.sh's own.
. /home/nvidia/hact/env.sh; O=$1; K=${2:-3}; TREE=$(cat $H/TREE_NT); G=$H/GO_HACT2_20261225.txt; [ -s $G ] && [ -s $H/GO_OPENSCENE_20261227.txt ] || { echo ZZOPEN_NO_GO; exit 2; }; say() { echo "$(date -u +%FT%TZ) $*"; }
until flock -w 3600 "$LOCKF" true; do :; done; gpu_take; say "ZZOPEN_FANS with the lock"; mkdir -p $O/fan $O/ex $O/log
$PY - $O $K 9>&- <<'PY'
import json, sys
O, K = sys.argv[1], int(sys.argv[2]); t = json.load(open(O + "/data/openscene/sample.json"))["tokens"]
for i in range(K): json.dump({"tokens": t[i::K]}, open(f"{O}/tokens.{i}.json", "w"))
PY
one() { mkdir -p $O/ex/$1; HACT_EXTRAS_DIR=$O/ex/$1 $PY $TREE/stack/scripts/hact_fan.py --probe-dir $SC --yield-file ${YS:-$H/YIELD_SIM} --bridge-code /home/nvidia/r8ns/code/pkg/code --config $CFGV --ckpt $CK --road-plane $ROAD --arm R8_LEGAL --device cuda \
  --label-backend pdm --label-workers 3 --label-python $LPY --pdm-code-dir $H/pdm_tap --go-file $G --out $O/fan/$1 --inputs $O/inputs.json.gz --bank1 $O/bank --bank1-kind navtest --logs-root $O/data/openscene/navsim_logs/trainval --metric-cache $O/exp/metric_cache_sim \
  --tokens-file $O/tokens.$1.json --part-every 100 --exact-dedup > $O/log/fan.$1.log 2>&1 9>&-; }
for i in $(seq 0 $((K-1))); do one $i & done; wait; n=$(grep -l ZZHACT_FAN_DONE $O/log/fan.*.log 2>/dev/null | wc -l); [ $n = $K ] && { say "ZZOPEN_FANS_DONE"; exit 0; }; tail -n 4 $O/log/fan.*.log; say "ZZOPEN_FAIL_fans ($n of $K)"; exit 1
