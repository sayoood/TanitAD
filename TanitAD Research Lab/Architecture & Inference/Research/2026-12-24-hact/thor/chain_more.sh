#!/bin/bash
# H-HACT2-21 (PREREG_HACT2V.md), detached: one training with the 63,135 further moments. Which recipe is settled by the sealed rule on the joined run Uf0: mark 1 of its card passed -> Nu0 (twin Uf0), else Np0 (twin Tp0).
# waits (own plans of the new moments: new_plans.sh cpu; the joined run read or stopped: chain_every.sh) -> recipe -> pictures back (PICS_ALL.ok, written after the checksums; needs the room of px/cells.npy) -> argv, launch check -> training -> reads on D and R1 -> judges.
# The pieces (lock, guard, stop line, gate, looks, judge) are those of chain_every.sh, taken from it word for word. Every step leaves its file. DRY=1 says what it would do. Start: cd /home/nvidia/hact && setsid nohup bash more/chain_more.sh >> chain_more.out 2>&1 < /dev/null &
K=$(cd "$(dirname "$0")" && pwd); . /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; R=$H/runs2; Q=$H/gate; O=$H/open; A=$O/around; FR=$W2/free; LK=$FR/look; WO=$H/WANT_OPEN; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; YU=$H/YIELD_MORE; P0=$PYTHONPATH; SLOW=99
CARD=$H/PREREG_HACT2V.md; CARD_SHA=69ef8be0ff7c1db37f0213f82618d494db278c9de046652838fd95288eb8b9cf; GO=$H/GO_NEWMOMENTS.txt; MIN_GB=${MIN_GB:-8}; UE=${UE:-$W2/READ_EVERY_Uf0.json}
eval "$(sed -n '/^say() {/,/^SETS=/p' $K/chain_every.sh)"; say() { local t="$*"; echo "$(date -u +%FT%TZ) ${t//ZZEVERY/ZZMORE}"; }
C=$(cat $H/COMMIT.nm 2>/dev/null); C12=${C:0:12}; T=$H/tree_$C12; S=$T/stack/scripts; WT=$(cat $H/WANT_$C12 2>/dev/null)
rule() { # Nu0 or Np0, by the card; the joined run stopped by its collapse line counts as not passed
  [ -e $R/Uf0/COLLAPSED ] && { echo Np0; return; }; $PY -c "import json, sys; print('Nu0' if json.load(open(sys.argv[1]))['marks']['1 DRIVES AS WELL'] else 'Np0')" $UE; }
argv_new() { # argv_new <arm> <twin> <out>: the twin's own argv as it ran; only where it reads and writes changes: one more pack with its pictures, own plans, labels of the levels, road users behind
  $PY - $R/$2/config.json $1 $3 <<PY
import json, sys
v = json.load(open(sys.argv[1]))["argv"]; a = dict(zip(v[::2], v[1::2])); assert len(a) * 2 == len(v)
more = {"--packs": "$W2/pack2_o.npz", "--cells": "$W2/po/cells.npy", "--free-plans": "$FR/free_2.npz"}
if a["--levels"] != "none": more["--levels"] = "$W2/lev/lev_o.npz"
if a["--around-files"] != "none": more["--around-files"] = "$W2/around_o.npz"
b = {**a, **{k: a[k] + "," + p for k, p in more.items()}, "--out": "$R/" + sys.argv[2], "--yield-file": "$YU"}
assert all(len(b[k].split(",")) == 3 for k in more) and list(a) == list(b)
json.dump([x for kv in b.items() for x in kv], open(sys.argv[3], "w")); print("options", len(b), "changed against $2:", sorted(k for k in b if a[k] != b[k]))
PY
}
judge() { # judge <reading> <twin's reading> <folder>: card H-HACT2-25's judge (alone, P; with the planner's plans, B), processor only
  local o=$FR/$3 r; [ -s $o/READ_FREE.json ] && return 0; mkdir -p $o
  ( export RUNS=$1,$2 FREE_OUT=$o CARD_NAME=H-HACT2-21 SC TREE_LAUNCH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=$T/stack:$S:$P0; J="nice -n 5 $PY $K/free_judge.py"
    sc() { nice -n 5 $LPY $S/hact2_free.py score --plans $o/plans_$1.npz --pack $W2/pack2_$1.npz --metric-cache $2 --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $o/s_$1 --workers 8; }
    $J prep r1s0 && sc r1s0 $MCS && $J choose && $J prep d && sc d $MC && $J read ) > $o/log.out 2>&1 || die "judge $3: $(tail -n 2 $o/log.out | cut -c1-400)"; say "$(tail -n 1 $o/READ_FREE.txt)"; }
if [ "${DRY:-0}" = 1 ]; then has() { [ -s "$1" ] && echo "  there    $1" || echo "  MISSING  $1"; }; say "DRY, commit $C12"
  for f in $CARD $GO $H/TAP_H2 $H/WANT_$C12 $Q/G-SUITE_$C12.json $S/hact2_gate.py $W2/pack2_o.npz $W2/po/{frames.json,state.json,rig.npy,basis.npz} $W2/lev/lev_o.npz $W2/around_o.npz $FR/free_2.npz $O/keep/PICS_ALL.ok $R/{Uf0,Tp0}/config.json $UE $K/{six_read,six_ego,free_judge,space_read,own_guard,every_read,more_read}.py $H/p/fixed2.npz; do has $f; done
  [ "$(sha256sum $CARD | cut -d' ' -f1)" = $CARD_SHA ] && echo "  the card is the sealed one" || echo "  THE CARD IS NOT THE SEALED ONE"; echo "  union of scoring records: $(ls $W2/mc_all | wc -l) recordings; px numbers $([ -e $W2/px/cells.npy ] && echo stored || echo gone)"
  export PYTHONPATH=$T/stack CUDA_VISIBLE_DEVICES=; for x in "Nu0 Uf0" "Np0 Tp0"; do set -- $x; t=$(mktemp); echo "  $1: $(argv_new $1 $2 $t 2>&1 | tail -n 1)"; $PY -c "import sys; sys.path[:0]=['$S','$T/stack']; import json, hact2_gate as G; print('  gate argv refusals', G.argv_refusals(G.PROFILES['h2-$1'], json.load(open('$t')), open('$H/TAP_H2').read().strip()))" 2>&1 | tail -n 1; rm -f $t; done; exit 0; fi
[ -s $GO ] || die "no go"; [ -n "$C" ] && [ -d $S ] && [ -n "$WT" ] || die "COMMIT.nm, its tree or WANT is not there"; grep -qs '"status": "PASS"' $Q/G-SUITE_$C12.json || die "the test record of $C12"; [ "$(sha256sum $CARD | cut -d' ' -f1)" = $CARD_SHA ] || die "the card is not the sealed one"
exec 7> $W2/chain_more.lock; flock -n 7 || die "another one runs"; rm -f $YU; say "ZZMORE_START commit $C12"
until grep -qs "ZZEVERY_DONE\|ZZEVERY_FAIL" $H/chain_every.out && ! pgrep -f "^bash every/chain_every.sh" > /dev/null; do sleep 60; done
[ -s $UE ] || [ -e $R/Uf0/COLLAPSED ] || die "the joined run has no reading: $(grep ZZEVERY_FAIL $H/chain_every.out | tail -n 1 | cut -c1-300)"
N=$(rule) || die "rule"; case $N in Nu0) TW=Uf0;; Np0) TW=Tp0;; *) die "rule says $N";; esac; TF=$R/$N/train.log; say "ZZMORE_RECIPE $N, twin $TW (Uf0: $(tail -n 1 $W2/READ_EVERY_Uf0.txt 2>/dev/null | cut -c1-300))"
until grep -qs ZZNEWPLANS_DONE $O/new_plans_cpu.out; do grep -qs ZZNEWPLANS_FAIL $O/new_plans_cpu.out && die "own plans: $(grep ZZNEWPLANS_FAIL $O/new_plans_cpu.out | tail -n 1 | cut -c1-300)"; sleep 60; done; until [ -e $O/keep/PICS_ALL.ok ]; do sleep 60; done
[ "$(free_gb)" -ge $MIN_GB ] || die "disk $(free_gb) GB, at least $MIN_GB"; say ZZMORE_READY
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$W2/mc_all OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CODE=$T HACT_ROOT=$H; mkdir -p $W2/log
[ ! -e $R/$N/COLLAPSED ] || die "the run collapsed: $(cut -c1-300 $R/$N/COLLAPSED)"
if [ ! -e $R/$N/final.pt ]; then AF=$Q/argv_h2-$N.json; f=$Q/PASS_${C12}_h2-$N.json; r=$(argv_new $N $TW $AF 2>&1) || die "argv ${r:0:400}"; say "ZZMORE_ARGV $r"; turn; lock
  [ -s $f ] || gate h2-$N $AF; [ -s $f ] || die "gate refused: $(tail -n 3 $Q/gate_h2-$N.log | cut -c1-600)"; say "ZZMORE_PASS $(step_s $f) s per step"; mkdir -p $R/$N; again=0
  while [ ! -e $R/$N/final.pt ]; do n0=$(cat $TF 2>/dev/null | wc -l); SINCE=$SECONDS; $PY $S/hact2_gate.py exec --pass-file $f --argv-file $AF >> $TF 2>&1 7>&- 9>&- & X=$!; if [ $N = Nu0 ]; then guard $X 7>&- 9>&-; fi; wait $X; rc=$?; rm -f $YU
    [ ! -e $R/$N/COLLAPSED ] || { free_; die "stop line: $(cut -c1-300 $R/$N/COLLAPSED)"; }; [ -e $R/$N/final.pt ] && break; new=$(tail -n +$((n0+1)) $TF); [ $rc = 7 ] && { free_; turn; lock; say "ZZMORE_GOES_ON $(tail -n 1 $TF | cut -c1-200)"; continue; }
    if [ $rc = 3 ] || [ $rc = 5 ] || grep -q "ZZHACTGATE-REFUSED\|ZZREFUSE_\|ZZHACT_NONFINITE" <<< "$new"; then die "training refused (rc $rc), no restart: $(tail -n 2 <<< "$new" | cut -c1-400)"; fi
    again=$((again+1)); [ $again -le 5 ] || die "training stopped a sixth time (rc $rc)"; say "ZZMORE_AGAIN $again of 5, rc $rc: $(tail -n 1 $TF | cut -c1-200)"; sleep 60; done; say "ZZMORE_TRAINED $(tail -n 1 $TF | cut -c1-200)"; fi
export HACT_METRIC_CACHE=$MC
if [ $N = Np0 ]; then for s in d r1s0; do free_look $s ${N}_$s; look $s ${N}_$s; done; free_; judge $N $TW judge_$N
else free_look d ${N}six_d --cameras six --around-files $W2/around_d.npz; free_look r1s0 ${N}six_r1s0 --cameras six --around-files $W2/around_r1s0.npz; free_look d ${N}one_d; free_look r1s0 ${N}one_r1s0
  look d ${N}_d_six --cameras six --maps --around-files $W2/around_d.npz; look d ${N}_d_sets --cameras $SETS --around-files $W2/around_d.npz; look r1s0 ${N}_r1s0_six --cameras six --around-files $W2/around_r1s0.npz; look r1s0 ${N}one_r1s0 --cameras one
  if [ ! -s $W2/${N}_ego.npz ]; then lock; $PY $K/six_ego.py run --run $R/$N/final.pt --out $W2/${N}_ego.npz >> $W2/log/look_$N.log 2>&1 9>&- || die "exchanges: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"; fi
  if [ ! -s $W2/space_$N.npz ]; then lock; $PY $K/space_read.py make $R/$N $W2/space_$N.npz 4 >> $W2/log/look_$N.log 2>&1 9>&- || die "spaces: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"; fi; free_
  for s in d r1s0; do [ -s $I/${N}six_$s.npz ] || $PY $K/six_read.py res $I/${N}_$([ $s = d ] && echo d_six || echo r1s0_six).npz $I/${N}six_$s.npz --pack $W2/pack2_$s.npz > $W2/log/res_$N.log 2>&1 || die "pick file: $(tail -n 1 $W2/log/res_$N.log | cut -c1-300)"; done; [ -s $I/${N}one_d.npz ] || ln $I/${N}_d_sets.npz $I/${N}one_d.npz
  [ -s $W2/READ_SPACE_$N.json ] || $PY $K/space_read.py judge $W2/space_$N.npz $W2/space_Tf0.npz $W2/READ_SPACE_$N.json > $W2/READ_SPACE_$N.txt 2>&1 || die "spaces: $(tail -n 1 $W2/READ_SPACE_$N.txt | cut -c1-300)"
  [ -s $W2/READ_SIX_$N.json ] || OMP_NUM_THREADS=3 $PY $K/six_read.py judge --name $N --twin-name $TW --twin $I/${TW}six_d.npz --twin-look "" > $W2/log/six_read_$N.log 2>&1 || die "judge: $(tail -n 2 $W2/log/six_read_$N.log | cut -c1-400)"; say "$(tail -n 1 $W2/READ_SIX_$N.txt)"
  judge ${N}six ${TW}six judge_${N}six; judge ${N}one ${TW}one judge_${N}one; judge ${N}six Tp0 judge_${N}six_Tp0; fi
$PY $K/more_read.py $N > $W2/log/more_read_$N.log 2>&1 || die "marks: $(tail -n 1 $W2/log/more_read_$N.log | cut -c1-300)"; say "$(tail -n 1 $W2/READ_MORE_$N.txt)"; say ZZMORE_DONE
