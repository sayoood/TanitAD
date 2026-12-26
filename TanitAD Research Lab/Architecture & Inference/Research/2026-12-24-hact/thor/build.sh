#!/bin/bash
# HAct data build on Thor, detached. Resumable: every step skips what is done. Stops itself when YIELD appears (the other approved training needs the machine).
. /home/nvidia/hact/env.sh
say() { echo "$(date -u +%FT%TZ) $*"; }
gpu_take; say "ZZHACT_BUILD start (lock held)"
shards() { $PY - "$1" 9>&- <<'PY'
import json, sys
W="/home/nvidia/hact/work/"; s=sys.argv[1]; t=json.load(open(W+f"tokens_{'r1' if s.startswith('r1') else s}.json"))["tokens"]
for i in range(3): json.dump({"tokens": t[i::3]}, open(W+f"tokens_{s}.{i}.json","w"))
PY
}
one() { local s=$1 i=$2 arm; FAN_OUT=$W/fan_sh/$s.$i TOKF=$W/tokens_$s.$i.json fan $s --tokens-file $W/tokens_$s.$i.json --part-every 100 --label-workers 4 --exact-dedup > $W/log/fan_$s.$i.log 2>&1; }
for s in r1s0 r1s1 train r2; do
  [ -e $W/fan/$s.done ] && continue
  shards $s; for i in 0 1 2; do one $s $i & done; wait
  n=0; for i in 0 1 2; do grep -q ZZHACT_FAN_DONE $W/log/fan_$s.$i.log && n=$((n+1)); done
  if [ $n = 3 ]; then touch $W/fan/$s.done; say "ZZHACT_FANSET $s done"; else [ -e $YF ] && { say ZZHACT_BUILD_YIELD; exit 7; }; say "ZZHACT_BUILD_FAIL $s ($n of 3)"; tail -n 3 $W/log/fan_$s.*.log; exit 1; fi
done
$PY $H/stack/scripts/hact_data.py feats --work $W --out $W --grid 4x10 --weights /home/nvidia/tanit-astra-research/models/dinov3_l --yield-file $YF >> $W/log/feats.log 2>&1 9>&-
grep -q ZZHACT_FEATS_DONE $W/log/feats.log || { [ -e $YF ] && { say ZZHACT_BUILD_YIELD; exit 7; }; say "ZZHACT_BUILD_FAIL feats"; tail -n 3 $W/log/feats.log; exit 1; }
say "ZZHACT_BUILD_DONE"
