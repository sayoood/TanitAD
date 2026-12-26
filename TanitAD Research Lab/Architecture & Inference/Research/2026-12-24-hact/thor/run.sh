#!/bin/bash
# HAct test on Thor, detached: gate -> training per arm, then inference and the read. Resumable; gives the machine back when YIELD appears.
. /home/nvidia/hact/env.sh
C=$(cat $H/COMMIT); C12=${C:0:12}; TREE=$H/tree_$C12; WT=$(cat $H/WANT_$C12); S=$TREE/stack/scripts; G=$H/gate; R=$H/runs; I=$W/infer
export PYTHONPATH=$TREE/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
say() { echo "$(date -u +%FT%TZ) $*"; }
stop() { say "$1"; exit ${2:-1}; }
grep -q '"status": "PASS"' $G/G-SUITE_$C12.json || stop ZZHACT_RUN_NO_SUITE
gpu_take; say "ZZHACT_RUN start commit $C12 (lock held)"
argv() { # argv <arm> <future> <shuffle> <seed>
$PY - "$@" 9>&- <<PY
import json, sys
n, fut, sh, seed = sys.argv[1:]
json.dump(["--pack","$W/pack_train.npz","--feats","$W/feats.npy","--out","$R/"+n,"--yield-file","$YF","--future",fut,"--w-fut","1.0","--w-lead","0.3","--base-drop","0.5","--shuffle-scores",sh,"--seed",seed,
  "--passes","10","--batch","32","--k-top","16","--k-rand","16","--lr","0.0002","--wd","0.01","--warmup","200","--clip","1.0","--ema","0.999","--precision","bf16","--device","cuda"], open("$G/argv_"+n+".json","w"))
PY
}
mkdir -p $G $R $I
one() { local n=$1 f="$G/PASS_${C12}_hact-$1.json" rc
  [ -e $R/$n/final.pt ] && return 0
  [ -e $YF ] && stop ZZHACT_RUN_YIELD 7
  argv "$@"
  if [ ! -s $f ]; then
    $PY $S/hact_gate.py run --profile hact-$n --argv-file $G/argv_$n.json --tree $TREE --commit $C --want-tree $WT --suite $G/G-SUITE_$C12.json --out $G > $G/gate_$n.log 2>&1 9>&-
    say "$(grep ZZHACTGATE $G/gate_$n.log | tail -n 1 | cut -c1-600)"
    [ -s $f ] || stop "ZZHACT_RUN_GATE_REFUSED $n"
  fi
  mkdir -p $R/$n; $PY $S/hact_gate.py exec --pass-file $f --argv-file $G/argv_$n.json >> $R/$n/train.log 2>&1 9>&-; rc=$?
  [ $rc = 7 ] && stop ZZHACT_RUN_YIELD 7
  [ -e $R/$n/final.pt ] || { tail -n 5 $R/$n/train.log; stop "ZZHACT_RUN_TRAIN_FAILED $n rc $rc"; }
  say "ZZHACT_ARM $n $(tail -n 1 $R/$n/train.log | cut -c1-300)"
}
inf() { # inf <arm|untrained> <set>
  local c=$R/$1/final.pt; [ $1 = untrained ] && c=untrained
  [ -s $I/$1_$2.npz ] && return 0
  $PY $S/hact_read.py infer --ckpt $c --pack $W/pack_$2.npz --feats $W/feats.npy --out $I/$1_$2.npz --device cuda >> $W/log/infer.log 2>&1 9>&- || { tail -n 5 $W/log/infer.log; stop "ZZHACT_RUN_INFER_FAILED $1 $2"; }
}
inf untrained r1s0; inf untrained r1s1; say ZZHACT_UNTRAINED
one A0 imagined 0 0; one B0 copy 0 0; one A1 imagined 0 1; one B1 copy 0 1; one X0 copy 1 0
for s in r1s0 r1s1 r2; do for n in A0 A1 B0 B1 X0; do inf $n $s; done; done
$PY $S/hact_read.py read --work $W --taniteval $TREE/taniteval --out $H/read > $W/log/read.log 2>&1 9>&- || { tail -n 5 $W/log/read.log; stop ZZHACT_RUN_READ_FAILED; }
grep ZZHACT_READ $W/log/read.log | cut -c1-1500
say ZZHACT_RUN_DONE
