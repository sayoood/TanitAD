#!/bin/bash
# HAct 2, data step 1 on Thor, detached: the planner's 149 plans, their true scores and the scorer's extras for D and X. Resumable; gives the machine back when YIELD appears.
. /home/nvidia/hact/env.sh
W2=$H/work2; TREE=$(cat $H/TREE_NT); GO2=$H/GO_HACT2_20261225.txt; [ -s $GO2 ] || { echo ZZHACT2_NO_GO; exit 2; }
say() { echo "$(date -u +%FT%TZ) $*"; }
gpu_take; say "ZZH2_FANS start (lock held)"
one() { local s=$1 i=$2; mkdir -p $W2/ex/$s.$i
  HACT_EXTRAS_DIR=$W2/ex/$s.$i $PY $TREE/stack/scripts/hact_fan.py --probe-dir $SC --yield-file $YF --bridge-code /home/nvidia/r8ns/code/pkg/code --config $CFGV --ckpt $CK --road-plane $ROAD --arm R8_LEGAL --device cuda \
     --label-backend pdm --label-workers 4 --label-python $LPY --pdm-code-dir $H/pdm_tap --go-file $GO2 --out $W2/fan_sh/$s.$i \
     --inputs $NTT/inputs/a1_inputs.json.gz --bank1 $NTT/v2ep_a1 --bank1-kind v2ep --v2ep-manifest $NTT/MANIFEST_A1.jsonl --v2ep-rigs $NTT/RIGS_A1.json --logs-root $NTR/navsim_logs/trainval --metric-cache $MC \
     --tokens-file $W2/tokens_$s.$i.json --part-every 100 --exact-dedup > $W2/log/fan_$s.$i.log 2>&1 9>&-; }
for s in d x; do
  [ -e $W2/$s.done ] && continue
  for i in 0 1 2; do one $s $i & done; wait
  n=0; for i in 0 1 2; do grep -q ZZHACT_FAN_DONE $W2/log/fan_$s.$i.log && n=$((n+1)); done
  if [ $n = 3 ]; then touch $W2/$s.done; say "ZZH2_FANSET $s done"; else [ -e $YF ] && { say ZZH2_YIELD; exit 7; }; tail -n 3 $W2/log/fan_$s.*.log; say "ZZH2_FAIL_fans $s ($n of 3)"; exit 1; fi
done
say ZZH2_FANS_DONE
