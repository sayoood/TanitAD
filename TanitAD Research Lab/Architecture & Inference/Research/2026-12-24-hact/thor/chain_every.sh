#!/bin/bash
# H-HACT2-28 (PREREG_HACT2AC.md), detached: arm Uf0 = every part in one run: Vf0's recipe (six cameras, rows behind the car, own motion hidden, the levels' far goals and names) with a latent space of its own per level and 48 plans of its own making.
# Made from chain_six.sh (which waited for Vf0 and was stopped before it started anything). Waits (the side pictures of all archives, around_rest.sh) -> checks the card, the archives and the disk -> lists of side pictures -> the GPU lock -> argv, gate -> training, with the stop line of card H-HACT2-17
# and pauses for the download's planner step -> reads on D and R1 -> the judges. Every step leaves its file and is skipped when the file is there. DRY=1 says what it would do; it starts, locks and writes nothing lasting.
# Start: cd /home/nvidia/hact && setsid nohup bash every/chain_every.sh >> chain_every.out 2>&1 < /dev/null &     (COMMIT.every, tree_<12>, WANT_<12> and gate/G-SUITE_<12>.json must be there)
K=$(cd "$(dirname "$0")" && pwd)      # this script's folder: six_read.py, six_ego.py, free_judge.py, space_read.py, own_guard.py, every_read.py and run_h2_ref.sh lie beside it
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; R=$H/runs2; Q=$H/gate; O=$H/open; A=$O/around; N=Uf0; TW=Tp0; FR=$W2/free; LK=$FR/look; YU=$H/YIELD_UF; WO=$H/WANT_OPEN; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; TF=$R/$N/train.log; 
CARD=$H/PREREG_HACT2AC.md; CARD_SHA=2868e4908d3913813951aa84509ee88fea472075856794f5b3fadbb9840f5920; GO6=$H/GO_JOINED_20261229.txt; MIN_GB=${MIN_GB:-10}; SLOW=14.0; P0=$PYTHONPATH      # P0: the environment's own path, for the family reader
say() { echo "$(date -u +%FT%TZ) $*"; }
die() { say "ZZEVERY_FAIL $*"; exit 1; }
lock() { [ -n "${TOK:-}" ] && return 0; exec 9>"$LOCKF"; flock -w 28800 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free_() { rel; trap - EXIT; exec 9>&-; }
alive() { pgrep -f "^bash ([^ ]*/)?$1( |\$)" > /dev/null 2>&1; }
real_fail() { grep "_FAIL" "$1" 2>/dev/null | grep -v "another one runs" | tail -n 1; }      # a second start that was turned away says nothing about the one that runs
asks() { local p; [ -s "$WO" ] && p=$(cut -d' ' -f1 "$WO" 2>/dev/null) && [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }      # a file whose writer is gone counts for nothing
turn() { local t=0; asks || return 0; say "ZZEVERY_TURN another step goes first: $(cat "$WO" 2>/dev/null)"; while asks && [ $t -lt 10800 ]; do sleep 5; t=$((t+5)); done; say "ZZEVERY_TURN_END after $t s"; }
yield_() { asks && { free_; turn; }; return 0; }      # between two reading steps the plan maker of the new moments gets its turn
guard() { # while it trains: a level that collapses stops the run (the card's stop line); the download's planner step gets its turn after half an hour
  while kill -0 $1 2>/dev/null; do sleep 30; $PY $K/own_guard.py $R/$N/metrics.jsonl > $R/$N/guard.txt 2>&1
    grep -q ZZGUARD_STOP $R/$N/guard.txt && [ ! -e $R/$N/COLLAPSED ] && { cp $R/$N/guard.txt $R/$N/COLLAPSED; touch $YU; say "ZZEVERY_COLLAPSED $(tail -n 1 $R/$N/guard.txt | cut -c1-300)"; }
    asks && [ ! -e $YU ] && [ $((SECONDS-SINCE)) -ge 1800 ] && { touch $YU; say "ZZEVERY_PAUSES for the download's planner step"; }; done; }
free_gb() { df --output=avail -BG /home | tail -n 1 | tr -dc 0-9; }

# ------------------------------------------------------------------------------------------------ the pieces
archives() { # every archive with side pictures is whole, and every recording the four packs name lies in one
  $PY - <<PY
import glob, json, os, sys
import numpy as np
why, got = [], set()
tars, recs = glob.glob("$A/*.tar"), glob.glob("$A/*.json")
for t in tars:
    j = t[:-4] + ".json"
    if not os.path.exists(j): why.append("no record beside " + os.path.basename(t))
for j in recs:
    q = json.load(open(j)); t = j[:-5] + ".tar"; got |= set(q["recordings"])
    if not os.path.exists(t) or os.path.getsize(t) != q["bytes"]: why.append("archive missing or of another size: " + os.path.basename(t))
    lack = sum((q.get("wanted_but_missing") or {}).values())                      # recording -> how many; a picture that is broken in the published archive itself cannot be had
    if lack > q["broken"]: why.append(os.path.basename(t) + " lacks %d wanted pictures, %d of them broken in the source" % (lack, q["broken"]))
why += ["unfinished " + os.path.basename(p) for p in glob.glob("$A/*.part")]
need = set()
for s in ("train", "x", "d", "r1s0"):
    with np.load("$W2/pack2_%s.npz" % s) as z: need |= set(map(str, np.unique(z["log"])))
if need - got: why.append("%d of %d recordings of the four packs are in no archive yet" % (len(need - got), len(need)))
print("%d archives, %d recordings needed, %d problems%s" % (len(tars), len(need), len(why), (": " + "; ".join(why[:4])) if why else ""))
sys.exit(1 if why else 0)
PY
}
argv_of() { # argv_of <around> <out file>: Tf0's own flags with the new options
  $PY - "$R/Tf0/config.json" "$1" "$2" <<PY
import json, sys
cfg, around, out = sys.argv[1:]
v = json.load(open(cfg))["argv"]
for k, x in (("--out", "$R/$N"), ("--yield-file", "$YU"), ("--k-free", "48"), ("--free-plans", "$FR/free_0.npz,$FR/free_1.npz"), ("--truth", "0"), ("--soft", "0.0"), ("--soft-file", "none"), ("--cams", "0.5"), ("--w-far", "0.05"), ("--w-man", "0.05"), ("--p-goal", "0.0"), ("--own", "0"),
             ("--levels", "$W2/lev/lev_train.npz,$W2/lev/lev_x.npz"), ("--own-pack", "none"), ("--w-spread", "0.002"), ("--around", around), ("--back", "20"), ("--hide", "0.5"),
             ("--around-files", "$W2/around_train.npz,$W2/around_x.npz")):
    if k in v: v[v.index(k) + 1] = x
    else: v += [k, x]
json.dump(v, open(out, "w"))
PY
}
argv_check() { # argv_check <argv file> <tree's scripts> <scratch dir>: the same options and values as the package's run_h2.sh writes for Uf0 (its function argv, run_h2_ref.sh beside this script)
  local YF S=$2 G=$3 CE=$W2/p1/cells.npy CX=$W2/px/cells.npy START=$R/young_Mf0_7779.pt TAP; TAP=$(cat $H/TAP_H2)
  eval "$(sed -n '/^argv() {/,/^}/p' $K/run_h2_ref.sh)"; YF=$YU; argv $N || return 1
  $PY - "$1" "$G/argv_h2-$N.json" <<PY
import json, sys
def pairs(v): return {v[i]: v[i + 1] for i in range(0, len(v), 2)}
a, b = (json.load(open(f)) for f in sys.argv[1:])
assert len(a) % 2 == 0 and len(b) % 2 == 0 and len(pairs(a)) == len(a) // 2, "an option twice"
a, b = pairs(a), pairs(b)
b["--around"] = a.get("--around") if a.get("--around") == "0.55" else b.get("--around")      # the card's other mix is the one difference a slow step may make
d = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
print("argv against run_h2.sh:", len(a), "options,", "the same" if not d else "DIFFERENT %s" % d)
sys.exit(1 if d else 0)
PY
}
step_s() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['checks']['G-LIVE']['details']['s_per_step'])" "$1" 2>/dev/null; }      # seconds per step the check measured
slow() { local s; s=$(step_s "$1"); [ -n "$s" ] && awk -v s="$s" -v m=$SLOW 'BEGIN { exit !(s > m) }'; }
gate() { # gate <profile> <argv file>; leaves PASS_ or FAIL_ in the gate folder
  $PY $S/hact2_gate.py run --profile $1 --argv-file $2 --tree $T --commit $C --want-tree $WT --suite $Q/G-SUITE_$C12.json --out $Q --tap $(cat $H/TAP_H2) --weights $ENC --held-out $W2/pack2_d.npz,$W2/pack2_r1s0.npz > $Q/gate_$1.log 2>&1 9>&-
  say "$(grep ZZHACTGATE $Q/gate_$1.log | tail -n 1 | cut -c1-900)"; }
look() { # look <pack> <out name> [flags]: the arm read on the pictures; written beside and moved, so that a half file is never taken for a whole one
  local s=$1 o=$2; shift 2; [ -s $I/$o.npz ] && return 0; yield_; lock
  $PY $S/hact2_read.py look --run $R/$N --pack $W2/pack2_$s.npz --cells $W2/$([ $s = r1s0 ] && echo p_r1 || echo p1)/cells.npy --weights $ENC --out $I/$o.part.npz "$@" >> $W2/log/look_$N.log 2>&1 9>&- || die "look $o: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"
  mv $I/$o.part.npz $I/$o.npz; say "ZZEVERY_LOOK $o"; }
free_look() { # free_look <pack> <out name> [flags]: the arm on its own 298 plans
  local s=$1 o=$2; shift 2; [ -s $LK/$o.npz ] && return 0; yield_; lock
  $PY $S/hact2_free.py look --run $R/$N --pack $W2/pack2_$s.npz --cells $W2/$([ $s = r1s0 ] && echo p_r1 || echo p1)/cells.npy --weights $ENC --shapes $H/p/fixed2.npz --out $LK/$o.npz --device cuda "$@" >> $W2/log/look_$N.log 2>&1 9>&- || die "alone $o: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"
  say "ZZEVERY_ALONE $o"; }
alone() { # alone <name of the reading>: card H-HACT2-25's judge on it, the twin beside; processor only
  local o=$FR/judge_$1; [ -s $o/READ_FREE.json ] && return 0; mkdir -p $o
  ( export RUNS=$1,$TW FREE_OUT=$o CARD_NAME=H-HACT2-28 SC TREE_LAUNCH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=$T/stack:$S:$P0; J="nice -n 5 $PY $K/free_judge.py"
    sc() { nice -n 5 $LPY $S/hact2_free.py score --plans $o/plans_$1.npz --pack $W2/pack2_$1.npz --metric-cache $2 --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $o/s_$1 --workers 8; }
    $J prep r1s0 && sc r1s0 $MCS && $J choose && $J prep d && sc d $MC && $J read ) > $o/log.out 2>&1 || die "judge $1: $(tail -n 2 $o/log.out | cut -c1-400)"
  say "$(tail -n 1 $o/READ_FREE.txt)"; }
SETS=one,front3,four,no_F0,no_L0,no_R0,no_L1,no_R1,no_B0

# ------------------------------------------------------------------------------------------------ DRY
C=$(cat $H/COMMIT.every 2>/dev/null); C12=${C:0:12}; T=$H/tree_$C12; S=$T/stack/scripts
if [ "${DRY:-0}" = 1 ]; then
  has() { if [ -s "$1" ]; then echo "  there    $1"; else echo "  MISSING  $1"; fi; }
  say "DRY: nothing is started, locked or written (scratch of the argv check is removed)"
  echo "commit: ${C:-none yet (COMMIT.every)}"
  if [ -n "$C" ]; then [ -d $S ] && echo "  there    $T" || echo "  MISSING  $T"; has $H/WANT_$C12; grep -qs '"status": "PASS"' $Q/G-SUITE_$C12.json && echo "  there    the PASS record of the tests of $C12" || echo "  MISSING  a PASS record of the tests: $Q/G-SUITE_$C12.json"; fi
  echo "inputs:"
  for f in $CARD $GO6 $H/TAP_H2 $R/Tf0/config.json $R/$TW/final.pt $R/young_Mf0_7779.pt $ENC/model.safetensors $FR/free_0.npz $FR/free_1.npz $W2/pack2_{train,x,d,r1s0}.npz $W2/p1/cells.npy $W2/px/cells.npy $W2/p_r1/cells.npy $W2/lev/lev_{train,x,d}.npz $I/${TW}{_d,_r1s0}.npz $LK/${TW}{_d,_r1s0}.npz $W2/space_Tf0.npz $H/p/fixed2.npz $H/p/ego/echo.npz $H/p/ego/run_Tf0/run0.npz $H/joint_read.py $H/work/pack_r1s0.npz $K/{six_read,six_ego,free_judge,space_read,own_guard,every_read}.py $K/run_h2_ref.sh; do has $f; done
  [ -s $CARD ] && { [ "$(sha256sum $CARD | cut -d' ' -f1)" = $CARD_SHA ] && echo "  the card's sha256 is the sealed one" || echo "  THE CARD IS NOT THE SEALED ONE"; }
  echo "a) waits for:"
  echo "  side pictures: $(grep -h ZZREST_DONE $O/around_rest.out 2>/dev/null | tail -n 1 | grep . || echo 'no ZZREST_DONE yet'); process $(alive around_rest.sh && echo runs || echo gone); fails: $(real_fail $O/around_rest.out | cut -c1-120 | grep . || echo none)"
  echo "b) archives: $(archives 2>&1 | tail -n 1); disk free $(free_gb) GB (at least $MIN_GB)"
  echo "c) lists of side pictures (hact2_around.py list --jobs 3, no --partial):"; for s in train x d r1s0; do has $W2/around_$s.npz; done
  echo "d) the GPU lock $LOCKF"
  tree=$S; [ -d "$tree" ] || tree=$H/x/tree_uf/stack/scripts
  if [ -s $R/Tf0/config.json ] && [ -s $K/run_h2_ref.sh ]; then tmp=$(mktemp -d); argv_of 0.7 $tmp/a.json; echo "e) $(PYTHONPATH=${tree%/scripts} argv_check $tmp/a.json $tree $tmp 2>&1 | tail -n 1)"
    echo "   $(PYTHONPATH=${tree%/scripts} CUDA_VISIBLE_DEVICES= $PY -c "import sys; sys.path[:0]=['$tree','${tree%/scripts}']; import json, hact2_gate as G; print('gate argv refusals h2-$N', G.argv_refusals(G.PROFILES['h2-$N'], json.load(open('$tmp/a.json')), open('$H/TAP_H2').read().strip()))" 2>&1 | tail -n 1)  (tree used here: $tree)"
    rm -f $tmp/a.json $tmp/argv_h2-$N.json; rmdir $tmp; fi
  echo "   then hact2_gate.py run --profile h2-$N --held-out pack2_d,pack2_r1s0; over $SLOW s per step: again with h2-$N-short and --around 0.55"
  echo "f) training into $R/$N (at most 5 restarts)"; has $R/$N/final.pt
  echo "g) reads, judge, families:"; for f in $I/${N}_d_six.npz $I/${N}_d_sets.npz $I/${N}_r1s0_six.npz $I/${N}one_r1s0.npz $LK/${N}{six,one}_{d,r1s0}.npz $W2/${N}_ego.npz $W2/space_$N.npz $W2/far47.npz $FR/judge_${N}{six,one}/READ_FREE.json $W2/READ_SIX_$N.json $W2/READ_SPACE_$N.json $W2/READ_EVERY_$N.json; do has $f; done
  exit 0; fi

# ------------------------------------------------------------------------------------------------ the run
[ -s $GO6 ] || die "no go"
[ -n "$C" ] && [ -d $S ] && [ -s $H/WANT_$C12 ] || die "COMMIT.every, its tree or WANT is not there"; WT=$(cat $H/WANT_$C12)
grep -qs '"status": "PASS"' $Q/G-SUITE_$C12.json || die "the test record of $C12"
exec 7> $W2/chain_every.lock; flock -n 7 || die "another one runs"
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CODE=$T HACT_ROOT=$H
for f in $K/{six_read,six_ego,free_judge,space_read,own_guard,every_read}.py $K/run_h2_ref.sh $H/joint_read.py $R/Tf0/config.json $R/$TW/final.pt $FR/free_0.npz $FR/free_1.npz $I/${TW}{_d,_r1s0}.npz $LK/${TW}{_d,_r1s0}.npz $W2/space_Tf0.npz $H/p/fixed2.npz $H/p/ego/echo.npz $H/p/ego/run_Tf0/run0.npz $W2/lev/lev_{train,x,d}.npz; do [ -s $f ] || die "$f is not there"; done
mkdir -p $W2/log $I $LK; rm -f $YU; say "ZZEVERY_START commit $C12"

# a) wait
while :; do
  f=$(real_fail $O/around_rest.out); [ -z "$f" ] || die "side pictures: ${f:0:200}"
  rest=""; grep -qs ZZREST_DONE $O/around_rest.out && rest=1; [ -n "$rest" ] || alive around_rest.sh || die "around_rest is gone without ZZREST_DONE"      # it waits for the main download and for around_back.sh, then fetches what both left out; a failed step of the main download (the new moments) is none of this arm's business
  [ -n "$rest" ] && break
  sleep ${NAP:-60}; done
say "ZZEVERY_WAITED $(grep -h ZZREST_DONE $O/around_rest.out | tail -n 1 | cut -c1-200)"

# b) check
[ "$(sha256sum $CARD | cut -d' ' -f1)" = $CARD_SHA ] || die "the card is not the sealed one"
r=$(archives 2>&1) || die "archives: ${r:0:400}"; say "ZZEVERY_ARCHIVES $r"
[ "$(free_gb)" -ge $MIN_GB ] || die "disk $(free_gb) GB, at least $MIN_GB"

# c) lists
for s in train x d r1s0; do [ -s $W2/around_$s.npz ] && continue
  OMP_NUM_THREADS=1 $PY $S/hact2_around.py list --pack $W2/pack2_$s.npz --tars $A --out $W2/around_$s.npz --jobs 3 > $W2/log/around_$s.log 2>&1 || die "list $s: $(tail -n 1 $W2/log/around_$s.log | cut -c1-400)"
  say "ZZEVERY_LIST $s $(tail -n 1 $W2/log/around_$s.log | cut -c1-300)"; done

# d) e) f) the lock, argv, gate, training
[ ! -e $R/$N/COLLAPSED ] || die "the run collapsed: $(cat $R/$N/COLLAPSED | cut -c1-300)"
if [ ! -e $R/$N/final.pt ]; then
  turn; lock
  AF=$Q/argv_h2-$N.json; argv_of 0.7 $AF || die "argv"; tmp=$W2/every_ref; mkdir -p $tmp; r=$(argv_check $AF $S $tmp 2>&1) || die "${r:0:600}"; say "ZZEVERY_ARGV $r"
  prof=h2-$N; f=$Q/PASS_${C12}_$prof.json
  if [ ! -s $Q/PASS_${C12}_h2-$N-short.json ]; then
    [ -s $f ] || slow $Q/FAIL_${C12}_$prof.json || gate $prof $AF
    rec=$f; [ -s $rec ] || rec=$Q/FAIL_${C12}_$prof.json
    if slow $rec; then prof=h2-$N-short; say "ZZEVERY_SHORT the check measured $(step_s $rec) s per step, over $SLOW: the card's other mix (profile $prof, --around 0.55)"; fi
  else prof=h2-$N-short; say "ZZEVERY_SHORT the pass file of $prof is there"; fi
  if [ $prof = h2-$N-short ]; then AF=$Q/argv_$prof.json; argv_of 0.55 $AF || die "argv"; r=$(argv_check $AF $S $tmp 2>&1) || die "${r:0:600}"; [ -s $Q/PASS_${C12}_$prof.json ] || gate $prof $AF; fi
  f=$Q/PASS_${C12}_$prof.json; [ -s $f ] || die "gate refused $prof: $(tail -n 3 $Q/gate_$prof.log | cut -c1-600)"
  say "ZZEVERY_PASS $prof, $(step_s $f) s per step"
  mkdir -p $R/$N; again=0
  while [ ! -e $R/$N/final.pt ]; do
    n0=$(cat $TF 2>/dev/null | wc -l)
    SINCE=$SECONDS; $PY $S/hact2_gate.py exec --pass-file $f --argv-file $AF >> $TF 2>&1 7>&- 9>&- & X=$!; guard $X 7>&- 9>&-; wait $X; rc=$?; rm -f $YU
    [ ! -e $R/$N/COLLAPSED ] || { free_; die "stop line: $(cat $R/$N/COLLAPSED | cut -c1-300)"; }
    [ -e $R/$N/final.pt ] && break
    new=$(tail -n +$((n0+1)) $TF)
    if [ $rc = 3 ] || [ $rc = 5 ] || grep -q "ZZHACTGATE-REFUSED\|ZZREFUSE_\|ZZHACT_NONFINITE" <<< "$new"; then die "training refused (rc $rc), no restart: $(tail -n 2 <<< "$new" | cut -c1-400)"; fi
    [ $rc = 7 ] && { free_; turn; lock; say "ZZEVERY_GOES_ON $(tail -n 1 $TF | cut -c1-200)"; continue; }      # a pause that was asked for is not one of the five
    again=$((again+1)); [ $again -le 5 ] || die "training stopped a sixth time (rc $rc): $(tail -n 2 $TF | cut -c1-400)"
    say "ZZEVERY_AGAIN $again of 5, rc $rc: $(tail -n 1 $TF | cut -c1-200)"; sleep ${PAUSE:-60}; done
  say "ZZEVERY_TRAINED $(tail -n 1 $TF | cut -c1-200)"
fi

# g) reads (GPU), then the judges (processor)
[ -s $R/$N/guard.txt ] && cp $R/$N/guard.txt $R/$N/guard_last.txt
free_look d ${N}six_d --cameras six --around-files $W2/around_d.npz
free_look r1s0 ${N}six_r1s0 --cameras six --around-files $W2/around_r1s0.npz
free_look d ${N}one_d
free_look r1s0 ${N}one_r1s0
look d ${N}_d_six --cameras six --maps --around-files $W2/around_d.npz
look d ${N}_d_sets --cameras $SETS --around-files $W2/around_d.npz
look r1s0 ${N}_r1s0_six --cameras six --around-files $W2/around_r1s0.npz
look r1s0 ${N}one_r1s0 --cameras one
if [ ! -s $W2/${N}_ego.npz ]; then yield_; lock; $PY $K/six_ego.py run --run $R/$N/final.pt --out $W2/${N}_ego.npz >> $W2/log/look_$N.log 2>&1 9>&- || die "exchanges: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"; say "ZZEVERY_EGO done"; fi
if [ ! -s $W2/space_$N.npz ]; then yield_; lock; $PY $K/space_read.py make $R/$N $W2/space_$N.npz 4 >> $W2/log/look_$N.log 2>&1 9>&- || die "spaces: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"; say "ZZEVERY_SPACES done"; fi
free_
[ -s $W2/far47.npz ] || { OMP_NUM_THREADS=2 $PY $K/six_ego.py far --out $W2/far47.npz > $W2/log/far47.log 2>&1 && say "$(tail -n 1 $W2/log/far47.log)" || say "ZZEVERY_NOTE the scenes outside today's picture were not listed: $(tail -n 1 $W2/log/far47.log | cut -c1-200)"; }
for s in d r1s0; do [ -s $I/${N}six_$s.npz ] || $PY $K/six_read.py res $I/${N}_$([ $s = d ] && echo d_six || echo r1s0_six).npz $I/${N}six_$s.npz --pack $W2/pack2_$s.npz > $W2/log/res_$N.log 2>&1 || die "pick file: $(tail -n 1 $W2/log/res_$N.log | cut -c1-300)"; done
[ -s $I/${N}one_d.npz ] || ln $I/${N}_d_sets.npz $I/${N}one_d.npz      # it holds the picks with today's picture in the form every reader takes
[ -s $W2/READ_SPACE_$N.json ] || $PY $K/space_read.py judge $W2/space_$N.npz $W2/space_Tf0.npz $W2/READ_SPACE_$N.json > $W2/READ_SPACE_$N.txt 2>&1 || die "spaces: $(tail -n 1 $W2/READ_SPACE_$N.txt | cut -c1-300)"; say "$(tail -n 1 $W2/READ_SPACE_$N.txt)"
if [ ! -s $W2/READ_SIX_$N.json ]; then OMP_NUM_THREADS=3 $PY $K/six_read.py judge --name $N --twin-name $TW --twin $I/${TW}_d.npz --twin-look "" > $W2/log/six_read_$N.log 2>&1 || die "judge: $(tail -n 2 $W2/log/six_read_$N.log | cut -c1-400)"; fi
say "$(tail -n 1 $W2/READ_SIX_$N.txt)"
alone ${N}six; alone ${N}one
$PY $K/every_read.py $N > $W2/log/every_read_$N.log 2>&1 || die "marks: $(tail -n 1 $W2/log/every_read_$N.log | cut -c1-300)"
say "$(tail -n 1 $W2/READ_EVERY_$N.txt)"; say "ZZEVERY_DONE"
