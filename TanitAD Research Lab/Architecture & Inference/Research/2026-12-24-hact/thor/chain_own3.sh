#!/bin/bash
# H-HACT2-17 (PREREG_HACT2R.md), detached: after the joint arm Jf0 is read and before the rest of the second seed Tf1. Every level in a latent space of its own: arm Fj0 on the recipe of Jf0 if that one kept its score (row A of its card), else Ft0 on the recipe of Tf0. Then its reads, then Tf1 goes on.
# chain_own3.sh = chain_own2.sh that never takes a failed reading of Jf0 for a failed mark; chain_own2.sh = chain_own.sh + turns with the download's planner step (open_chain2.sh): while WANT_OPEN is there its batch has the GPU; the training pauses through its own yield file and goes on at the same step under the same pass.
# DRY=1 says what it would do with either base. Nothing here is started twice: a finished step leaves its file.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; C=$(cat $H/COMMIT.own); C12=${C:0:12}; T=$H/tree_$C12; S=$T/stack/scripts; Q=$H/gate; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; R=$H/runs2; LV=$W2/lev; OW=$W2/own; SPREAD=0.002
say() { echo "$(date -u +%FT%TZ) $*"; }; HELD=""; hold() { touch "${YF:?}"; HELD=1; }; go_on() { [ -n "$HELD" ] && rm -f "${YF:?}"; HELD=""; }      # the yield file is only ever taken away by whoever put it there
die() { say "ZZOWN_FAIL $*"; go_on; exit 1; }
lock() { exec 9>"$LOCKF"; flock -w 28800 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free_() { rel; trap - EXIT; exec 9>&-; }
WO=${WO:-$H/WANT_OPEN}; asks() { local p; [ -s "$WO" ] && p=$(cut -d' ' -f1 "$WO" 2>/dev/null) && [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }      # a file whose writer is gone counts for nothing
turn() { local t=0; asks || return 0; say "ZZOWN_TURN the download's planner step goes first: $(cat "$WO" 2>/dev/null)"; while asks && [ $t -lt ${LONG:-10800} ]; do sleep 5; t=$((t+5)); done; say "ZZOWN_TURN_END after $t s"; }
base() { # base J|T: the arm's name, its twin, its options
  if [ $1 = J ]; then N=Fj0; TW=Jf0; X="0.5 0.05 0.05 16 $LV/lev_train.npz,$LV/lev_x.npz $OW/train/own_train.npz"; else N=Ft0; TW=Tf0; X="0.0 0.0 0.0 0 none none"; fi
  set -- $X; $PY - "$Q/argv_h2-$N.json" <<PY
import json, sys
v = json.load(open("$R/Tf0/config.json"))["argv"]
for k, x in (("--out", "$R/$N"), ("--soft", "0.0"), ("--soft-file", "none"), ("--truth", "0"), ("--cams", "$1"), ("--w-far", "$2"), ("--w-man", "$3"), ("--p-goal", "0.0"), ("--own", "$4"), ("--levels", "$5"), ("--own-pack", "$6"), ("--w-spread", "$SPREAD")):
    if k in v: v[v.index(k) + 1] = x
    else: v += [k, x]
json.dump(v, open(sys.argv[1], "w"))
PY
}
refusals() { $PY -c "import sys; sys.path[:0]=['$S','$T/stack']; import json, hact2_gate as G; print('refusals', '$N', G.argv_refusals(G.PROFILES['h2-$N'], json.load(open('$Q/argv_h2-$N.json')), open('$H/TAP_H2').read().strip()))"; }
look() { local n=$1 s=$2 o=$3; shift 3; [ -s $I/$o.npz ] || $PY $S/hact2_read.py look --run $R/$n --pack $W2/pack2_$s.npz --cells $W2/$([ $s = r1s0 ] && echo p_r1 || echo p1)/cells.npy --weights $ENC --out $I/$o.npz "$@" >> $W2/log/look_$N.log 2>&1 9>&- || die "look $o: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"; say "ZZOWN_LOOK $o"; }
guard() { # while it trains: a level that collapses stops the run at the next look (the card's stop line); a collapsed run is kept for the diagnosis and never read as a result
  while kill -0 $1 2>/dev/null; do sleep 30; $PY $H/own_guard.py $R/$N/metrics.jsonl > $R/$N/guard.txt 2>&1; grep -q ZZGUARD_STOP $R/$N/guard.txt && [ ! -e $YF ] && { hold; GAVE=""; say "ZZOWN_COLLAPSED $(tail -n 1 $R/$N/guard.txt | cut -c1-300)"; continue; }; asks && [ ! -e $YF ] && [ $((SECONDS-SINCE)) -ge ${REST:-1800} ] && { hold; GAVE=1; say "ZZOWN_PAUSES for the download's planner step"; }; done; }
for f in $LV/lev_train.npz $LV/lev_x.npz $OW/train/own_train.npz $OW/eval139/own_eval139.npz $H/own_read.py $H/space_read.py $H/own_guard.py $H/joint_read.py $H/fam_joint.sh $I/Tf0_d.npz; do [ -s $f ] || die "$f is not there"; done; [ -d $S ] && grep -q '"status": "PASS"' $Q/G-SUITE_$C12.json || die "the test record of $C12"
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
[ "${DRY:-0}" = 1 ] && { for b in J T; do base $b; refusals; done; say "DRY commit $C12"; exit 0; }
JO=$H/chain_joint.out; say "ZZOWN_START commit $C12"; P=$(pgrep -f "^bash $H/chain_joint.sh" | head -n 1); [ -n "$P" ] || grep -q "ZZJOINTREAD\|ZZJOINT_FAIL" $JO || die "the joint arm's chain is not there"
until grep -q "ZZJOINTREAD\|ZZJOINT_FAIL" $JO || { [ -n "$P" ] && ! kill -0 $P 2>/dev/null; }; do sleep 10; done
if [ -n "$P" ] && kill -0 $P 2>/dev/null; then hold; say "ZZOWN_HOLD the second seed waits"; while kill -0 $P 2>/dev/null; do sleep 5; done; fi; go_on
grep -q ZZJOINTREAD $JO || die "the joint run was not read, so the base cannot be chosen"
if grep -q "ZZJOINTREAD A:pass" $JO && [ -e $R/Jf0/final.pt ]; then base J; else base T; fi; say "ZZOWN_BASE $N on the recipe of $TW: $(grep -h "ZZJOINTREAD\|ZZJOINT_FAIL" $JO | tail -n 1 | cut -c1-200)"; turn; lock
if [ ! -e $R/$N/final.pt ]; then f=$Q/PASS_${C12}_h2-$N.json
  [ -s $f ] || { $PY $S/hact2_gate.py run --profile h2-$N --argv-file $Q/argv_h2-$N.json --tree $T --commit $C --want-tree $(cat $H/WANT_$C12) --suite $Q/G-SUITE_$C12.json --out $Q --tap $(cat $H/TAP_H2) --weights $ENC > $Q/gate_h2-$N.log 2>&1 9>&-; say "$(grep ZZHACTGATE $Q/gate_h2-$N.log | tail -n 1 | cut -c1-900)"; }
  if [ ! -s $f ]; then free_; rest=1; say "ZZOWN_FAIL gate refused: $(tail -n 3 $Q/gate_h2-$N.log | cut -c1-600)"
  else mkdir -p $R/$N; while :; do GAVE=""; SINCE=$SECONDS; $PY $S/hact2_gate.py exec --pass-file $f --argv-file $Q/argv_h2-$N.json >> $R/$N/train.log 2>&1 9>&- & X=$!; guard $X 9>&-; wait $X; go_on
      [ ! -e $R/$N/final.pt ] && [ -n "$GAVE" ] || break; free_; turn; lock; say "ZZOWN_GOES_ON $(tail -n 1 $R/$N/train.log | cut -c1-100)"; done
    [ -e $R/$N/final.pt ] || { say "ZZOWN_FAIL training: $(tail -n 2 $R/$N/train.log | cut -c1-400)"; rest=1; free_; }; fi; fi
if [ -z "${rest:-}" ]; then say "ZZOWN_TRAINED $(tail -n 1 $R/$N/train.log | cut -c1-200)"
  look $N d ${N}_d --exchange --silent; look $N r1s0 ${N}_r1s0; look $TW d ${TW}_ds --silent
  for n in $N $TW; do [ -s $W2/space_$n.npz ] || CODE=$T $PY $H/space_read.py make $R/$n $W2/space_$n.npz 4 >> $W2/log/look_$N.log 2>&1 9>&- || die "spaces $n: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"; done; say "ZZOWN_SPACES"
  if [ $TW = Jf0 ]; then look $N d ${N}_dc --every 5 --cameras two,three,five,narrow,two_of_three,one; [ -s $I/${N}_own.npz ] || $PY $S/hact2_read.py own --run $R/$N --pack $OW/eval139/own_eval139.npz --weights $ENC --out $I/${N}_own.npz >> $W2/log/look_$N.log 2>&1 9>&- || die "own"; fi; free_
  CODE=$T $PY $H/space_read.py judge $W2/space_$N.npz $W2/space_$TW.npz $W2/READ_SPACE_$N.json > $W2/READ_SPACE_$N.txt 2>&1 || die "spaces: $(tail -n 1 $W2/READ_SPACE_$N.txt | cut -c1-300)"; say "$(tail -n 1 $W2/READ_SPACE_$N.txt)"
  CODE=$T $PY $H/own_read.py $N $TW > $W2/READ_OWN_$N.txt 2>&1 || die "read: $(tail -n 1 $W2/READ_OWN_$N.txt | cut -c1-300)"; say "$(tail -n 1 $W2/READ_OWN_$N.txt)"
  [ $TW = Jf0 ] && { CODE=$T $PY $H/joint_read.py $N Tf0 > $W2/READ_JOINT_$N.txt 2>&1 && say "beside it, the joint arm's own card: $(tail -n 1 $W2/READ_JOINT_$N.txt)" || say "the joint arm's card was not read: $(tail -n 1 $W2/READ_JOINT_$N.txt | cut -c1-200)"; }
  bash $H/fam_joint.sh $N > $W2/READ_FAM_$N.txt 2>&1 && say "ZZOWN_FAMILIES done" || say "ZZOWN_FAMILIES stopped: $(tail -n 1 $W2/READ_FAM_$N.txt | cut -c1-200)"; fi
if [ -s $R/Tf1/ckpt.pt ] && [ ! -e $R/Tf1/final.pt ]; then cp $H/COMMIT.enc $H/COMMIT.tmp && mv $H/COMMIT.tmp $H/COMMIT; unset PYTHONPATH; lock; bash $H/run_h2.sh Tf1 9>&- && say "ZZOWN_TF1 done" || say "ZZOWN_TF1 stopped"; free_; fi; say ZZOWN_DONE
