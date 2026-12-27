#!/bin/bash
# H-HACT2-15 (PREREG_HACT2P.md), detached: after the data question's arm Sa0 is read and before the rest of the second seed Tf1: the joint arm Jf0 = the recipe of Tf0 + levels up to 30 s + our augmented set + sets of cameras. Then its reads, then Tf1 goes on. DRY=1 says what it would do.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; C=$(cat $H/COMMIT.joint); C12=${C:0:12}; T=$H/tree_$C12; S=$T/stack/scripts; Q=$H/gate; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; R=$H/runs2; N=Jf0; LV=$W2/lev; OW=$W2/own
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZJOINT_FAIL $*"; rm -f $YF; exit 1; }
lock() { exec 9>"$LOCKF"; flock -w 28800 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free_() { rel; trap - EXIT; exec 9>&-; }
argv() { $PY - "$Q/argv_h2-$N.json" <<PY
import json, sys
v = json.load(open("$R/Tf0/config.json"))["argv"]
for k, x in (("--out", "$R/$N"), ("--soft", "0.0"), ("--soft-file", "none"), ("--truth", "0"), ("--cams", "0.5"), ("--w-far", "0.05"), ("--w-man", "0.05"), ("--p-goal", "0.0"), ("--own", "16"), ("--levels", "$LV/lev_train.npz,$LV/lev_x.npz"), ("--own-pack", "$OW/train/own_train.npz")):
    if k in v: v[v.index(k) + 1] = x
    else: v += [k, x]
json.dump(v, open(sys.argv[1], "w"))
PY
}
look() { local n=$1 s=$2 o=$3; shift 3; [ -s $I/$o.npz ] || $PY $S/hact2_read.py look --run $R/$n --pack $W2/pack2_$s.npz --cells $W2/$([ $s = r1s0 ] && echo p_r1 || echo p1)/cells.npy --weights $ENC --out $I/$o.npz "$@" >> $W2/log/look_$N.log 2>&1 9>&- || die "look $o: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"; say "ZZJOINT_LOOK $o"; }
[ -s $LV/lev_train.npz ] && [ -s $LV/lev_x.npz ] && [ -s $LV/lev_d.npz ] && [ -s $OW/train/own_train.npz ] && [ -s $OW/eval139/own_eval139.npz ] && [ -d $S ] && grep -q '"status": "PASS"' $Q/G-SUITE_$C12.json && [ -s $I/Tf0_d.npz ] && [ -s $I/Tf0_r1s0.npz ] && [ -s $H/joint_read.py ] || die "something is not there"; argv
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
[ "${DRY:-0}" = 1 ] && { say "DRY commit $C12, argv $(cat $Q/argv_h2-$N.json)"; $PY -c "import sys; sys.path[:0]=['$S','$T/stack']; import json, hact2_gate as G; print('refusals', G.argv_refusals(G.PROFILES['h2-$N'], json.load(open('$Q/argv_h2-$N.json')), open('$H/TAP_H2').read().strip()))"; exit 0; }
say "ZZJOINT_START commit $C12"; P=$(pgrep -f "^bash $H/chain_thin.sh" | head -n 1); [ -n "$P" ] || grep -q "ZZTHINREAD\|ZZTHIN_FAIL" $H/chain_thin.out || die "the data question's chain is not there"
until grep -q "ZZTHINREAD\|ZZTHIN_FAIL" $H/chain_thin.out || { [ -n "$P" ] && ! kill -0 $P 2>/dev/null; }; do sleep 10; done
if [ -n "$P" ]; then touch $YF; say "ZZJOINT_HOLD the second seed waits"; while kill -0 $P 2>/dev/null; do sleep 5; done; fi; rm -f $YF; lock
if [ ! -e $R/$N/final.pt ]; then f=$Q/PASS_${C12}_h2-$N.json
  [ -s $f ] || { $PY $S/hact2_gate.py run --profile h2-$N --argv-file $Q/argv_h2-$N.json --tree $T --commit $C --want-tree $(cat $H/WANT_$C12) --suite $Q/G-SUITE_$C12.json --out $Q --tap $(cat $H/TAP_H2) --weights $ENC > $Q/gate_h2-$N.log 2>&1 9>&-; say "$(grep ZZHACTGATE $Q/gate_h2-$N.log | tail -n 1 | cut -c1-900)"; }
  [ -s $f ] || { free_; rest=1; say "ZZJOINT_FAIL gate refused: $(tail -n 3 $Q/gate_h2-$N.log | cut -c1-600)"; }
  if [ -s $f ]; then mkdir -p $R/$N; $PY $S/hact2_gate.py exec --pass-file $f --argv-file $Q/argv_h2-$N.json >> $R/$N/train.log 2>&1 9>&-; [ -e $R/$N/final.pt ] || { say "ZZJOINT_FAIL training: $(tail -n 2 $R/$N/train.log | cut -c1-400)"; rest=1; free_; }; fi; fi
if [ -z "${rest:-}" ]; then say "ZZJOINT_TRAINED $(tail -n 1 $R/$N/train.log | cut -c1-200)"
  look $N d ${N}_d --exchange; look $N r1s0 ${N}_r1s0; look $N d ${N}_dc --every 5 --cameras two,three,five,narrow,two_of_three,one; look Tf0 d Tf0_dx --exchange
  [ -s $I/${N}_own.npz ] || $PY $S/hact2_read.py own --run $R/$N --pack $OW/eval139/own_eval139.npz --weights $ENC --out $I/${N}_own.npz >> $W2/log/look_$N.log 2>&1 9>&- || die "own"; free_
  CODE=$T $PY $H/joint_read.py $N Tf0 > $W2/READ_JOINT_$N.txt 2>&1 || die "read: $(tail -n 1 $W2/READ_JOINT_$N.txt | cut -c1-300)"; say "$(tail -n 1 $W2/READ_JOINT_$N.txt)"
  bash $H/fam_joint.sh $N > $W2/READ_FAM_$N.txt 2>&1 && say "ZZJOINT_FAMILIES done" || say "ZZJOINT_FAMILIES stopped: $(tail -n 1 $W2/READ_FAM_$N.txt | cut -c1-200)"; fi
if [ -s $R/Tf1/ckpt.pt ] && [ ! -e $R/Tf1/final.pt ]; then cp $H/COMMIT.enc $H/COMMIT.tmp && mv $H/COMMIT.tmp $H/COMMIT; unset PYTHONPATH; lock; bash $H/run_h2.sh Tf1 9>&- && say "ZZJOINT_TF1 done" || say "ZZJOINT_TF1 stopped"; free_; fi; say ZZJOINT_DONE
