#!/bin/bash
# H-HACT2-23 (PREREG_HACT2X.md), detached: arm Vf0 = Tf0's recipe with six cameras around the car, rows behind it, its own motion hidden in part of the training, and the levels of Jf0.
# waits (the arm before; the side pictures of all archives, around_rest.sh) -> checks the card, the archives and the disk -> lists of side pictures -> the GPU lock -> argv, gate -> training -> reads on D and R1 -> the judge -> families and lead rows on R1.
# Every step leaves its file and is skipped when the file is there. DRY=1 says what it would do and which inputs exist now; it starts, locks and writes nothing lasting.
# Start: cd /home/nvidia/hact && setsid nohup bash chain_six.sh >> chain_six.out 2>&1 < /dev/null &     (COMMIT.six, tree_<12>, WANT_<12> and gate/G-SUITE_<12>.json must be there)
K=$(cd "$(dirname "$0")" && pwd)      # this script's folder: six_read.py, six_ego.py, lead_rows.py and run_h2_ref.sh lie beside it
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; R=$H/runs2; Q=$H/gate; O=$H/open; A=$O/around; N=Vf0; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; TF=$R/$N/train.log; FAM=$W2/s15r_$N
CARD=$H/PREREG_HACT2X.md; CARD_SHA=1a626a115aa13d7e6a8df5c7869ed1b88525dc9c27f1c9509d9fa42faae78a52; GO6=$H/GO_SIXCAM_20261228.txt; MIN_GB=${MIN_GB:-10}; SLOW=14.0; P0=$PYTHONPATH      # P0: the environment's own path, for the family reader
say() { echo "$(date -u +%FT%TZ) $*"; }
die() { say "ZZSIX_FAIL $*"; exit 1; }
lock() { [ -n "${TOK:-}" ] && return 0; exec 9>"$LOCKF"; flock -w 28800 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free_() { rel; trap - EXIT; exec 9>&-; }
alive() { pgrep -f "^bash ([^ ]*/)?$1( |\$)" > /dev/null 2>&1; }
real_fail() { grep "_FAIL" "$1" 2>/dev/null | grep -v "another one runs" | tail -n 1; }      # a second start that was turned away says nothing about the one that runs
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
for k, x in (("--out", "$R/$N"), ("--truth", "0"), ("--soft", "0.0"), ("--soft-file", "none"), ("--cams", "0.5"), ("--w-far", "0.05"), ("--w-man", "0.05"), ("--p-goal", "0.0"), ("--own", "0"),
             ("--levels", "$W2/lev/lev_train.npz,$W2/lev/lev_x.npz"), ("--own-pack", "none"), ("--w-spread", "0.0"), ("--around", around), ("--back", "20"), ("--hide", "0.5"),
             ("--around-files", "$W2/around_train.npz,$W2/around_x.npz")):
    if k in v: v[v.index(k) + 1] = x
    else: v += [k, x]
json.dump(v, open(out, "w"))
PY
}
argv_check() { # argv_check <argv file> <tree's scripts> <scratch dir>: the same options and values as the package's run_h2.sh writes for Vf0 (its function argv, run_h2_ref.sh beside this script)
  local S=$2 G=$3 CE=$W2/p1/cells.npy CX=$W2/px/cells.npy START=$R/young_Mf0_7779.pt TAP; TAP=$(cat $H/TAP_H2)
  eval "$(sed -n '/^argv() {/,/^}/p' $K/run_h2_ref.sh)"; argv Vf0 || return 1
  $PY - "$1" "$G/argv_h2-Vf0.json" <<PY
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
  local s=$1 o=$2; shift 2; [ -s $I/$o.npz ] && return 0; lock
  $PY $S/hact2_read.py look --run $R/$N --pack $W2/pack2_$s.npz --cells $W2/$([ $s = r1s0 ] && echo p_r1 || echo p1)/cells.npy --weights $ENC --out $I/$o.part.npz "$@" >> $W2/log/look_$N.log 2>&1 9>&- || die "look $o: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"
  mv $I/$o.part.npz $I/$o.npz; say "ZZSIX_LOOK $o"; }
SETS=one,front3,four,no_F0,no_L0,no_R0,no_L1,no_R1,no_B0

# ------------------------------------------------------------------------------------------------ DRY
C=$(cat $H/COMMIT.six 2>/dev/null); C12=${C:0:12}; T=$H/tree_$C12; S=$T/stack/scripts
if [ "${DRY:-0}" = 1 ]; then
  has() { if [ -s "$1" ]; then echo "  there    $1"; else echo "  MISSING  $1"; fi; }
  say "DRY: nothing is started, locked or written (scratch of the argv check is removed)"
  echo "commit: ${C:-none yet (COMMIT.six)}"
  if [ -n "$C" ]; then [ -d $S ] && echo "  there    $T" || echo "  MISSING  $T"; has $H/WANT_$C12; grep -qs '"status": "PASS"' $Q/G-SUITE_$C12.json && echo "  there    the PASS record of the tests of $C12" || echo "  MISSING  a PASS record of the tests: $Q/G-SUITE_$C12.json"; fi
  echo "inputs:"
  for f in $CARD $GO6 $H/TAP_H2 $R/Tf0/config.json $R/young_Mf0_7779.pt $ENC/model.safetensors $W2/pack2_{train,x,d,r1s0}.npz $W2/p1/cells.npy $W2/px/cells.npy $W2/p_r1/cells.npy $W2/lev/lev_{train,x,d}.npz $I/Tf0_d.npz $H/p/ego/echo.npz $H/p/ego/run_Tf0/run0.npz $H/joint_read.py $H/fam2.py $H/work/pack_r1s0.npz $K/six_read.py $K/six_ego.py $K/lead_rows.py $K/run_h2_ref.sh; do has $f; done
  [ -s $CARD ] && { [ "$(sha256sum $CARD | cut -d' ' -f1)" = $CARD_SHA ] && echo "  the card's sha256 is the sealed one" || echo "  THE CARD IS NOT THE SEALED ONE"; }
  echo "a) waits for:"
  echo "  chain_own3: $(grep -h 'ZZOWN_DONE\|ZZOWN_FAIL' $H/chain_own.out 2>/dev/null | tail -n 1 | cut -c1-120 | grep . || echo 'no end yet'); process $(alive chain_own3.sh && echo runs || echo gone)"
  echo "  side pictures: $(grep -h ZZREST_DONE $O/around_rest.out 2>/dev/null | tail -n 1 | grep . || echo 'no ZZREST_DONE yet'); process $(alive around_rest.sh && echo runs || echo gone); fails: $(real_fail $O/around_rest.out | cut -c1-120 | grep . || echo none)"
  echo "b) archives: $(archives 2>&1 | tail -n 1); disk free $(free_gb) GB (at least $MIN_GB)"
  echo "c) lists of side pictures (hact2_around.py list --jobs 3, no --partial):"; for s in train x d r1s0; do has $W2/around_$s.npz; done
  echo "d) the GPU lock $LOCKF"
  tree=$S; [ -d "$tree" ] || tree=$H/x/tree_mm/stack/scripts
  if [ -s $R/Tf0/config.json ] && [ -s $K/run_h2_ref.sh ]; then tmp=$(mktemp -d); argv_of 0.7 $tmp/a.json; echo "e) $(PYTHONPATH=${tree%/scripts} argv_check $tmp/a.json $tree $tmp 2>&1 | tail -n 1)"
    echo "   $(PYTHONPATH=${tree%/scripts} CUDA_VISIBLE_DEVICES= $PY -c "import sys; sys.path[:0]=['$tree','${tree%/scripts}']; import json, hact2_gate as G; print('gate argv refusals h2-$N', G.argv_refusals(G.PROFILES['h2-$N'], json.load(open('$tmp/a.json')), open('$H/TAP_H2').read().strip()))" 2>&1 | tail -n 1)  (tree used here: $tree)"
    rm -f $tmp/a.json $tmp/argv_h2-Vf0.json; rmdir $tmp; fi
  echo "   then hact2_gate.py run --profile h2-$N --held-out pack2_d,pack2_r1s0; over $SLOW s per step: again with h2-$N-short and --around 0.55"
  echo "f) training into $R/$N (at most 5 restarts)"; has $R/$N/final.pt
  echo "g) reads, judge, families:"; for f in $I/${N}_d_six.npz $I/${N}_d_sets.npz $I/${N}_r1s0_six.npz $I/${N}one_r1s0.npz $W2/${N}_ego.npz $W2/far47.npz $I/${N}six_r1s0.npz $W2/READ_SIX_$N.json $FAM/fam_r1.txt $FAM/lead_r1.txt; do has $f; done
  exit 0; fi

# ------------------------------------------------------------------------------------------------ the run
[ -s $GO6 ] || die "no go"
[ -n "$C" ] && [ -d $S ] && [ -s $H/WANT_$C12 ] || die "COMMIT.six, its tree or WANT is not there"; WT=$(cat $H/WANT_$C12)
grep -qs '"status": "PASS"' $Q/G-SUITE_$C12.json || die "the test record of $C12"
exec 7> $W2/chain_six.lock; flock -n 7 || die "another one runs"
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CODE=$T HACT_ROOT=$H
for f in $K/six_read.py $K/six_ego.py $K/lead_rows.py $K/run_h2_ref.sh $H/joint_read.py $H/fam2.py $R/Tf0/config.json $I/Tf0_d.npz $H/p/ego/echo.npz $H/p/ego/run_Tf0/run0.npz $W2/lev/lev_train.npz $W2/lev/lev_x.npz $W2/lev/lev_d.npz; do [ -s $f ] || die "$f is not there"; done
mkdir -p $W2/log $I $FAM; say "ZZSIX_START commit $C12"

# a) wait
while :; do
  own=""; grep -qs "ZZOWN_DONE\|ZZOWN_FAIL" $H/chain_own.out && own=1
  if ! alive chain_own3.sh; then [ -n "$own" ] || die "chain_own3 is gone and left neither ZZOWN_DONE nor ZZOWN_FAIL"; else own=""; fi
  f=$(real_fail $O/around_rest.out); [ -z "$f" ] || die "side pictures: ${f:0:200}"
  rest=""; grep -qs ZZREST_DONE $O/around_rest.out && rest=1; [ -n "$rest" ] || alive around_rest.sh || die "around_rest is gone without ZZREST_DONE"      # it waits for the main download and for around_back.sh, then fetches what both left out; a failed step of the main download (the new moments) is none of this arm's business
  [ -n "$own" ] && [ -n "$rest" ] && break
  sleep ${NAP:-60}; done
say "ZZSIX_WAITED $(grep -h 'ZZOWN_DONE\|ZZOWN_FAIL' $H/chain_own.out | tail -n 1 | cut -c1-200)"

# b) check
[ "$(sha256sum $CARD | cut -d' ' -f1)" = $CARD_SHA ] || die "the card is not the sealed one"
r=$(archives 2>&1) || die "archives: ${r:0:400}"; say "ZZSIX_ARCHIVES $r"
[ "$(free_gb)" -ge $MIN_GB ] || die "disk $(free_gb) GB, at least $MIN_GB"

# c) lists
for s in train x d r1s0; do [ -s $W2/around_$s.npz ] && continue
  OMP_NUM_THREADS=1 $PY $S/hact2_around.py list --pack $W2/pack2_$s.npz --tars $A --out $W2/around_$s.npz --jobs 3 > $W2/log/around_$s.log 2>&1 || die "list $s: $(tail -n 1 $W2/log/around_$s.log | cut -c1-400)"
  say "ZZSIX_LIST $s $(tail -n 1 $W2/log/around_$s.log | cut -c1-300)"; done

# d) e) f) the lock, argv, gate, training
if [ ! -e $R/$N/final.pt ]; then
  lock
  AF=$Q/argv_h2-$N.json; argv_of 0.7 $AF || die "argv"; tmp=$W2/six_ref; mkdir -p $tmp; r=$(argv_check $AF $S $tmp 2>&1) || die "${r:0:600}"; say "ZZSIX_ARGV $r"
  prof=h2-$N; f=$Q/PASS_${C12}_$prof.json
  if [ ! -s $Q/PASS_${C12}_h2-$N-short.json ]; then
    [ -s $f ] || slow $Q/FAIL_${C12}_$prof.json || gate $prof $AF
    rec=$f; [ -s $rec ] || rec=$Q/FAIL_${C12}_$prof.json
    if slow $rec; then prof=h2-$N-short; say "ZZSIX_SHORT the check measured $(step_s $rec) s per step, over $SLOW: the card's other mix (profile $prof, --around 0.55)"; fi
  else prof=h2-$N-short; say "ZZSIX_SHORT the pass file of $prof is there"; fi
  if [ $prof = h2-$N-short ]; then AF=$Q/argv_$prof.json; argv_of 0.55 $AF || die "argv"; r=$(argv_check $AF $S $tmp 2>&1) || die "${r:0:600}"; [ -s $Q/PASS_${C12}_$prof.json ] || gate $prof $AF; fi
  f=$Q/PASS_${C12}_$prof.json; [ -s $f ] || die "gate refused $prof: $(tail -n 3 $Q/gate_$prof.log | cut -c1-600)"
  say "ZZSIX_PASS $prof, $(step_s $f) s per step"
  mkdir -p $R/$N; again=0
  while [ ! -e $R/$N/final.pt ]; do
    if [ -e $YF ]; then free_; say "ZZSIX_YIELD waits while $YF is there"; while [ -e $YF ]; do sleep 30; done; lock; fi
    n0=$(cat $TF 2>/dev/null | wc -l)
    $PY $S/hact2_gate.py exec --pass-file $f --argv-file $AF >> $TF 2>&1 9>&-; rc=$?
    [ -e $R/$N/final.pt ] && break
    new=$(tail -n +$((n0+1)) $TF)
    if [ $rc = 3 ] || [ $rc = 5 ] || grep -q "ZZHACTGATE-REFUSED\|ZZREFUSE_\|ZZHACT_NONFINITE" <<< "$new"; then die "training refused (rc $rc), no restart: $(tail -n 2 <<< "$new" | cut -c1-400)"; fi
    [ $rc = 7 ] && { say "ZZSIX_YIELDED $(tail -n 1 $TF | cut -c1-200)"; sleep 5; continue; }      # a pause that was asked for is not one of the five
    again=$((again+1)); [ $again -le 5 ] || die "training stopped a sixth time (rc $rc): $(tail -n 2 $TF | cut -c1-400)"
    say "ZZSIX_AGAIN $again of 5, rc $rc: $(tail -n 1 $TF | cut -c1-200)"; sleep ${PAUSE:-60}; done
  say "ZZSIX_TRAINED $(tail -n 1 $TF | cut -c1-200)"
fi

# g) reads (GPU), then the judge and the families (processor)
look d ${N}_d_six --cameras six --maps --around-files $W2/around_d.npz
look d ${N}_d_sets --cameras $SETS --around-files $W2/around_d.npz
look r1s0 ${N}_r1s0_six --cameras six --around-files $W2/around_r1s0.npz
look r1s0 ${N}one_r1s0 --cameras one
if [ ! -s $W2/${N}_ego.npz ]; then lock; $PY $K/six_ego.py run --run $R/$N/final.pt --out $W2/${N}_ego.npz >> $W2/log/look_$N.log 2>&1 9>&- || die "exchanges: $(tail -n 1 $W2/log/look_$N.log | cut -c1-300)"; say "ZZSIX_EGO done"; fi
free_
[ -s $W2/far47.npz ] || { OMP_NUM_THREADS=2 $PY $K/six_ego.py far --out $W2/far47.npz > $W2/log/far47.log 2>&1 && say "$(tail -n 1 $W2/log/far47.log)" || say "ZZSIX_NOTE the scenes outside today's picture were not listed: $(tail -n 1 $W2/log/far47.log | cut -c1-200)"; }
if [ ! -s $W2/READ_SIX_$N.json ]; then OMP_NUM_THREADS=3 $PY $K/six_read.py judge --name $N > $W2/log/six_read_$N.log 2>&1 || die "judge: $(tail -n 2 $W2/log/six_read_$N.log | cut -c1-400)"; fi
say "$(tail -n 1 $W2/READ_SIX_$N.txt)"
[ -s $I/${N}six_r1s0.npz ] || { $PY $K/six_read.py res $I/${N}_r1s0_six.npz $I/${N}six_r1s0.npz --pack $W2/pack2_r1s0.npz > $W2/log/res_$N.log 2>&1 || die "pick file: $(tail -n 1 $W2/log/res_$N.log | cut -c1-300)"; }
if [ ! -s $FAM/fam_r1.json ]; then PYTHONPATH=$P0 TREE_LAUNCH=$TREE_LAUNCH SC=$SC OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= nice -n 5 $PY $H/fam2.py $FAM/fam_r1.json PL0:${N}six Tf0:${N}six PL0:${N}one Tf0:${N}one > $FAM/fam_r1.txt 2>&1 || die "families: $(tail -n 1 $FAM/fam_r1.txt | cut -c1-300)"; fi
[ -s $FAM/lead_r1.txt ] || $PY $K/lead_rows.py $FAM/fam_r1.txt > $FAM/lead_r1.txt 2>&1 || die "lead rows: $(tail -n 1 $FAM/lead_r1.txt | cut -c1-300)"
say "ZZSIX_FAMILIES separated worse on R1: $(grep -c '^  WORSE' $FAM/fam_r1.txt) rows ($FAM/fam_r1.txt); rows on room to the road user ahead: $FAM/lead_r1.txt"
say "ZZSIX_DONE"
