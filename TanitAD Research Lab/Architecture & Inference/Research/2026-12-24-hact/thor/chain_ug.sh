#!/bin/bash
# H-HACT2-29 (PREREG_HACT2AD.md), detached: the joined HAct 2 goes on learning, arm Ug1 = Uf0's own argv started from Uf0's own final weights, another order of scenes. Which scenes is settled by the sealed rule: Np0 passed ADOPT -> the 63,135 new moments too (profile h2-Ug1), driver Np0; else Uf0's scenes (h2-Ug1-known), driver Tp0.
# waits (chain_more.sh done, the go file) -> argv, launch check -> training with the stop line of the own spaces -> reads on D and R1 -> judges against the driver, Uf0 and Tp0 -> marks (goes_on_read.py).
# Made from chain_more.sh. Every step leaves its file. DRY=1 says what it would do. Start: cd /home/nvidia/hact && setsid nohup bash more/chain_ug.sh >> chain_ug.out 2>&1 < /dev/null &
K=$(cd "$(dirname "$0")" && pwd); . /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; R=$H/runs2; Q=$H/gate; O=$H/open; A=$O/around; FR=$W2/free; LK=$FR/look; WO=$H/WANT_OPEN; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; YU=$H/YIELD_UG; P0=$PYTHONPATH; SLOW=99
CARD=$H/PREREG_HACT2AD.md; CARD_SHA=ec5314bee04e6a60a40a43bce81f2466b6ec0a406990ec2bbc1b3c8bb12e3e0b; GO=$H/GO_UG1.txt; N=Ug1; OLD=Uf0; MIN_GB=${MIN_GB:-8}; UE=${UE:-$W2/READ_MORE_Np0.json}
eval "$(sed -n '/^say() {/,/^SETS=/p' $K/chain_every.sh)"; say() { local t="$*"; echo "$(date -u +%FT%TZ) ${t//ZZEVERY/ZZGOON}"; }
C=$(cat $H/COMMIT.ug 2>/dev/null); C12=${C:0:12}; T=$H/tree_$C12; S=$T/stack/scripts; WT=$(cat $H/WANT_$C12 2>/dev/null)
rule() { # new or known, by the card
  $PY -c "import json, sys; print('new' if json.load(open(sys.argv[1]))['marks']['2 ADOPT'] else 'known')" $UE; }
argv_new() { # argv_new <new|known> <out>: Uf0's own argv as it ran; only the start, the seed, where it writes and (new) one more pack with its pictures, own plans, labels of the levels, road users behind
  $PY - $R/$OLD/config.json $1 $2 <<PY
import hashlib, json, sys
v = json.load(open(sys.argv[1]))["argv"]; a = dict(zip(v[::2], v[1::2])); assert len(a) * 2 == len(v)
w = "$R/$OLD/final.pt"; s = hashlib.sha256(open(w, "rb").read()).hexdigest()[:16]; assert s == json.load(open("$R/$OLD/summary.json"))["sha256"][:16]
more = {"--packs": "$W2/pack2_o.npz", "--cells": "$W2/po/cells.npy", "--free-plans": "$FR/free_2.npz", "--levels": "$W2/lev/lev_o.npz", "--around-files": "$W2/around_o.npz"} if sys.argv[2] == "new" else {}
b = {**a, **{k: a[k] + "," + p for k, p in more.items()}, "--start": s, "--start-file": w, "--seed": "1", "--out": "$R/$N", "--yield-file": "$YU"}
assert all(len(b[k].split(",")) == 3 for k in more) and list(a) == list(b)
json.dump([x for kv in b.items() for x in kv], open(sys.argv[3], "w")); print("options", len(b), "changed against $OLD:", sorted(k for k in b if a[k] != b[k]))
PY
}
judge() { # judge <reading> <twin's reading> <folder>: card H-HACT2-25's judge (alone, P; with the planner's plans, B), processor only
  local o=$FR/$3 r; [ -s $o/READ_FREE.json ] && return 0; mkdir -p $o
  ( export RUNS=$1,$2 FREE_OUT=$o CARD_NAME=H-HACT2-29 SC TREE_LAUNCH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=$T/stack:$S:$P0; J="nice -n 5 $PY $K/free_judge.py"
    sc() { nice -n 5 $LPY $S/hact2_free.py score --plans $o/plans_$1.npz --pack $W2/pack2_$1.npz --metric-cache $2 --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $o/s_$1 --workers 8; }
    $J prep r1s0 && sc r1s0 $MCS && $J choose && $J prep d && sc d $MC && $J read ) > $o/log.out 2>&1 || die "judge $3: $(tail -n 2 $o/log.out | cut -c1-400)"; say "$(tail -n 1 $o/READ_FREE.txt)"; }
prof() { [ $1 = new ] && echo h2-$N || echo h2-$N-known; }
if [ "${DRY:-0}" = 1 ]; then has() { [ -s "$1" ] && echo "  there    $1" || echo "  MISSING  $1"; }; say "DRY, commit $C12"
  for f in $CARD $GO $H/TAP_H2 $H/WANT_$C12 $Q/G-SUITE_$C12.json $S/hact2_gate.py $W2/pack2_{train,x,o,d,r1s0}.npz $W2/p1/cells.npy $W2/p{x,o}/{frames.json,state.json,rig.npy,basis.npz} $W2/lev/lev_{train,x,o,d}.npz $W2/around_{train,x,o,d,r1s0}.npz $FR/free_{0,1,2}.npz $R/$OLD/{config.json,final.pt} $UE $K/{six_read,six_ego,free_judge,space_read,own_guard,every_read,goes_on_read}.py $H/p/fixed2.npz $W2/far47.npz $W2/space_Tf0.npz $LK/{Tp0,Np0,Uf0six,Uf0one}_{d,r1s0}.npz $I/{Tp0,Np0}_d.npz; do has $f; done
  [ "$(sha256sum $CARD 2>/dev/null | cut -d' ' -f1)" = $CARD_SHA ] && echo "  the card is the sealed one" || echo "  THE CARD IS NOT THE SEALED ONE"; echo "  union of scoring records: $(ls $W2/mc_all | wc -l) recordings; disk $(free_gb) GB; rule now: $(rule 2>&1 | tail -n 1)"
  export PYTHONPATH=$T/stack CUDA_VISIBLE_DEVICES=; for x in new known; do t=$(mktemp); echo "  $x: $(argv_new $x $t 2>&1 | tail -n 1)"; $PY -c "import sys; sys.path[:0]=['$S','$T/stack']; import json, hact2_gate as G; print('  gate argv refusals', '$(prof $x)', G.argv_refusals(G.PROFILES['$(prof $x)'], json.load(open('$t')), open('$H/TAP_H2').read().strip()))" 2>&1 | tail -n 1; rm -f $t; done; exit 0; fi
[ -s $GO ] || die "no go"; [ -n "$C" ] && [ -d $S ] && [ -n "$WT" ] || die "COMMIT.ug, its tree or WANT is not there"; grep -qs '"status": "PASS"' $Q/G-SUITE_$C12.json || die "the test record of $C12"; [ "$(sha256sum $CARD | cut -d' ' -f1)" = $CARD_SHA ] || die "the card is not the sealed one"
exec 7> $W2/chain_ug.lock; flock -n 7 || die "another one runs"; rm -f $YU; say "ZZGOON_START commit $C12"
until grep -qs "ZZMORE_DONE\|ZZMORE_FAIL" $H/chain_more.out && ! pgrep -f "^bash more/chain_more.sh" > /dev/null; do sleep 60; done
[ -s $UE ] || die "the run on the new moments has no reading: $(grep ZZMORE_FAIL $H/chain_more.out | tail -n 1 | cut -c1-300)"
WHAT=$(rule) || die "rule"; case $WHAT in new) TW=Np0;; known) TW=Tp0;; *) die "rule says $WHAT";; esac; PR=$(prof $WHAT); TF=$R/$N/train.log; say "ZZGOON_RECIPE $PR, driver $TW, start $OLD ($(tail -n 1 $W2/READ_MORE_Np0.txt | cut -c1-200))"
[ "$(free_gb)" -ge $MIN_GB ] || die "disk $(free_gb) GB, at least $MIN_GB"; say ZZGOON_READY
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$W2/mc_all OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CODE=$T HACT_ROOT=$H; mkdir -p $W2/log
[ ! -e $R/$N/COLLAPSED ] || die "the run collapsed: $(cut -c1-300 $R/$N/COLLAPSED)"
if [ ! -e $R/$N/final.pt ]; then AF=$Q/argv_$PR.json; f=$Q/PASS_${C12}_$PR.json; r=$(argv_new $WHAT $AF 2>&1) || die "argv ${r:0:400}"; say "ZZGOON_ARGV $r"; turn; lock
  [ -s $f ] || gate $PR $AF; [ -s $f ] || die "gate refused: $(tail -n 3 $Q/gate_$PR.log | cut -c1-600)"; say "ZZGOON_PASS $(step_s $f) s per step"; mkdir -p $R/$N; again=0
  while [ ! -e $R/$N/final.pt ]; do n0=$(cat $TF 2>/dev/null | wc -l); SINCE=$SECONDS; $PY $S/hact2_gate.py exec --pass-file $f --argv-file $AF >> $TF 2>&1 7>&- 9>&- & X=$!; guard $X 7>&- 9>&-; wait $X; rc=$?; rm -f $YU
    [ ! -e $R/$N/COLLAPSED ] || { free_; die "stop line: $(cut -c1-300 $R/$N/COLLAPSED)"; }; [ -e $R/$N/final.pt ] && break; new=$(tail -n +$((n0+1)) $TF); [ $rc = 7 ] && { free_; turn; lock; say "ZZGOON_GOES_ON $(tail -n 1 $TF | cut -c1-200)"; continue; }
    if [ $rc = 3 ] || [ $rc = 5 ] || grep -q "ZZHACTGATE-REFUSED\|ZZREFUSE_\|ZZHACT_NONFINITE" <<< "$new"; then die "training refused (rc $rc), no restart: $(tail -n 2 <<< "$new" | cut -c1-400)"; fi
    again=$((again+1)); [ $again -le 5 ] || die "training stopped a sixth time (rc $rc)"; say "ZZGOON_AGAIN $again of 5, rc $rc: $(tail -n 1 $TF | cut -c1-200)"; sleep 60; done; say "ZZGOON_TRAINED $(tail -n 1 $TF | cut -c1-200)"; fi
export HACT_METRIC_CACHE=$MC
free_look d ${N}six_d --cameras six --around-files $W2/around_d.npz; free_look r1s0 ${N}six_r1s0 --cameras six --around-files $W2/around_r1s0.npz; free_look d ${N}one_d; free_look r1s0 ${N}one_r1s0
  look d ${N}_d_six --cameras six --maps --around-files $W2/around_d.npz; look d ${N}_d_sets --cameras $SETS --around-files $W2/around_d.npz; look r1s0 ${N}_r1s0_six --cameras six --around-files $W2/around_r1s0.npz; look r1s0 ${N}one_r1s0 --cameras one
  if [ ! -s $W2/${N}_ego.npz ]; then lock; $PY $K/six_ego.py run --run $R/$N/final.pt --out $W2/${N}_ego.npz >> $W2/log/look_$N.log 2>&1 9>&- || die "exchanges: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"; fi
  if [ ! -s $W2/space_$N.npz ]; then lock; $PY $K/space_read.py make $R/$N $W2/space_$N.npz 4 >> $W2/log/look_$N.log 2>&1 9>&- || die "spaces: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"; fi; free_
  for s in d r1s0; do [ -s $I/${N}six_$s.npz ] || $PY $K/six_read.py res $I/${N}_$([ $s = d ] && echo d_six || echo r1s0_six).npz $I/${N}six_$s.npz --pack $W2/pack2_$s.npz > $W2/log/res_$N.log 2>&1 || die "pick file: $(tail -n 1 $W2/log/res_$N.log | cut -c1-300)"; done; [ -s $I/${N}one_d.npz ] || ln $I/${N}_d_sets.npz $I/${N}one_d.npz
  [ -s $W2/READ_SPACE_$N.json ] || $PY $K/space_read.py judge $W2/space_$N.npz $W2/space_Tf0.npz $W2/READ_SPACE_$N.json > $W2/READ_SPACE_$N.txt 2>&1 || die "spaces: $(tail -n 1 $W2/READ_SPACE_$N.txt | cut -c1-300)"
  [ -s $W2/READ_SIX_$N.json ] || OMP_NUM_THREADS=3 $PY $K/six_read.py judge --name $N --twin-name $TW --twin $I/${TW}_d.npz --twin-look "" > $W2/log/six_read_$N.log 2>&1 || die "judge: $(tail -n 2 $W2/log/six_read_$N.log | cut -c1-400)"; say "$(tail -n 1 $W2/READ_SIX_$N.txt)"
  judge ${N}six $TW judge_${N}six; judge ${N}one $TW judge_${N}one; judge ${N}six ${OLD}six judge_${N}six_$OLD; judge ${N}one ${OLD}one judge_${N}one_$OLD; [ $TW = Tp0 ] || judge ${N}six Tp0 judge_${N}six_Tp0
$PY $K/goes_on_read.py $N $TW $OLD > $W2/log/goes_on_read_$N.log 2>&1 || die "marks: $(tail -n 1 $W2/log/goes_on_read_$N.log | cut -c1-300)"; say "$(tail -n 1 $W2/READ_GOES_ON_$N.txt)"; say ZZGOON_DONE
