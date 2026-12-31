#!/bin/bash
# H-HACT-NAVTEST-1, step 1 on Thor, detached: the planner's 149 plans and their true scores on navtest, both inference seeds. Resumable; gives the machine back when YIELD appears.
. /home/nvidia/hact/env_nt.sh
gpu_take; say "ZZNT_FANS start (lock held)"
$PY - $SITE_IN $WN 9>&- <<'PY' || stop ZZNT_FAIL_tokens
import gzip, json, sys
t = sorted(json.load(gzip.open(sys.argv[1], "rt", encoding="utf-8"))["tokens"]); W = sys.argv[2]
json.dump({"tokens": t}, open(W + "/tokens_nt.json", "w"))
for i in range(3): json.dump({"tokens": t[i::3]}, open(W + f"/tokens_nt.{i}.json", "w"))
print("tokens", len(t))
PY
one() { local s=$1 i=$2 arm=R8_LEGAL; [ $s = nts1 ] && arm=R8_LEGAL_s1
  $PY $TREE/stack/scripts/hact_fan.py --probe-dir $SC --yield-file $YF --bridge-code /home/nvidia/r8ns/code/pkg/code --config $CFGV --ckpt $CK --road-plane $ROAD --arm $arm --device cuda \
     --label-backend pdm --label-workers 4 --label-python $H/label_py_nt.sh --pdm-code-dir $R10RL_IN_PDM_CODE_DIR --go-file $H/GO_HACT_NAVTEST_20261225.txt --out $WN/fan_sh/$s.$i \
     --inputs $SITE_IN --bank1 $SITE_BANK --bank1-kind navtest --logs-root $SITE_LOGS --metric-cache $SITE_MC --tokens-file $WN/tokens_nt.$i.json --part-every 100 --exact-dedup > $WN/log/fan_$s.$i.log 2>&1 9>&-; }
for s in nts0 nts1; do
  [ -e $WN/$s.done ] && continue
  for i in 0 1 2; do one $s $i & done; wait
  n=0; for i in 0 1 2; do grep -q ZZHACT_FAN_DONE $WN/log/fan_$s.$i.log && n=$((n+1)); done
  if [ $n = 3 ]; then touch $WN/$s.done; say "ZZNT_FANSET $s done"; else [ -e $YF ] && stop ZZNT_YIELD 7; tail -n 3 $WN/log/fan_$s.*.log; stop "ZZNT_FAIL_fans $s ($n of 3)"; fi
done
say ZZNT_FANS_DONE
