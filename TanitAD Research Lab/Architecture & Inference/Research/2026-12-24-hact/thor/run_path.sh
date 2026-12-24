#!/bin/bash
# H-HACT-PATH-1 on Thor, detached: waits for the image features and the suite record, then per run gate -> training, then inference and the read. Resumable; gives the machine back when YIELD appears.
. /home/nvidia/hact/env.sh
C=$(cat $H/COMMIT); C12=${C:0:12}; TREE=$H/tree_$C12; WT=$(cat $H/WANT_$C12); S=$TREE/stack/scripts; G=$H/gate; R=$H/runs; I=$W/infer; F=$W/p26x64/feats.npy; PF=$W/p26x64/pfeats.npy
export PYTHONPATH=$TREE/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
say() { echo "$(date -u +%FT%TZ) $*"; }
stop() { say "$1"; exit ${2:-1}; }
[ -s $H/GO_HACT_PATH_20261224.txt ] || stop ZZHACT_RUN_NO_GO
until grep -q ZZHACT_PATH_FEATS_END $H/feats_path.out; do pgrep -f "feats_pat[h].sh" > /dev/null || { sleep 5; grep -q ZZHACT_PATH_FEATS_END $H/feats_path.out || stop "ZZHACT_RUN_FAILED features died"; }; sleep 20; done
grep -q ZZHACT_FEATS_DONE $H/feats_path.out || stop "ZZHACT_RUN_FAILED features $(tail -n 1 $H/feats_path.out)"; say "ZZHACT_PATH features done"
until [ -s $G/G-SUITE_$C12.json ]; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_path.out && stop "ZZHACT_RUN_FAILED suite"; sleep 20; done
grep -q '"status": "PASS"' $G/G-SUITE_$C12.json || stop ZZHACT_RUN_NO_SUITE
gpu_take; say "ZZHACT_RUN start commit $C12 (lock held)"
argv() { $PY - "$@" 9>&- <<PY
import json, sys
n, seed, reg = sys.argv[1:]
json.dump(["--pack","$W/pack_train.npz","--feats","$F","--pfeats","$PF","--out","$R/"+n,"--yield-file","$YF","--future","copy","--w-fut","1.0","--w-lead","0.3","--base-drop","0.5","--shuffle-scores","0","--seed",seed,
  "--passes","10","--batch","32","--k-top","16","--k-rand","16","--lr","0.0002","--wd","0.01","--warmup","200","--clip","1.0","--ema","0.999","--precision","bf16","--grid","4x10","--path","26x64",
  "--w-reg",reg,"--device","cuda"], open("$G/argv_"+n+".json","w"))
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
inf() { # inf <name> <ckpt|untrained> <set> <out set name> [flags]
  local n=$1 c=$2 s=$3 o=$4; shift 4
  [ -s $I/${n}_$o.npz ] && return 0
  $PY $S/hact_read.py infer --ckpt $c --pack $W/pack_$s.npz --feats $F --pfeats $PF --out $I/${n}_$o.npz --device cuda "$@" >> $W/log/infer_path.log 2>&1 9>&- || { tail -n 5 $W/log/infer_path.log; stop "ZZHACT_RUN_INFER_FAILED $n $o"; }
}
inf untrainedP untrained r1s0 r1s0 --untrained-future copy; inf untrainedP untrained r1s1 r1s1 --untrained-future copy
one P0 0 1.0; one P1 1 1.0; one PL0 0 0.0013; one PL1 1 0.0013
for n in P0 P1 PL0 PL1; do for s in r1s0 r1s1; do inf $n $R/$n/final.pt $s $s; done; inf $n $R/$n/final.pt r2 r2 --path-controls; inf $n $R/$n/final.pt train train6000 --limit 6000; done
$PY $S/hact_read.py path --work $W --taniteval $TREE/taniteval --out $H/read > $W/log/read_path.log 2>&1 9>&- || { tail -n 5 $W/log/read_path.log; stop ZZHACT_RUN_READ_FAILED; }
grep ZZHACT_PATH_READ $W/log/read_path.log | cut -c1-1800
say ZZHACT_RUN_DONE
