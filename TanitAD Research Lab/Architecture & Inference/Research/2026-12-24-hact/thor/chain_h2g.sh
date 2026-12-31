#!/bin/bash
# H-HACT2-7, detached (PREREG_HACT2G.md): Ra0 (training against learning scenes by heart), Sa0 only if the card asks for it, the recipe, its two full seeds with one or four layouts at inference, the choice of the final form, navtest only if bar 3 holds. DRY=1 with FAKE=R|M|S and VIEW4=0|1 and BAR3=0|1: says what it would do.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; C12=$(cut -c1-12 $H/COMMIT); S=$H/tree_$C12/stack/scripts
say() { echo "$(date -u +%FT%TZ) $*"; }
do_() { if [ "${DRY:-0}" = 1 ]; then say "DRY $*"; else "$@"; fi; }
lock() { [ "${DRY:-0}" = 1 ] && return 0; exec 9>"$LOCKF"; flock -w 7200 9 || { say "ZZHACT2H_FAIL lock"; exit 14; }; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || { say "ZZHACT2H_FAIL token"; exit 14; }; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free() { [ "${DRY:-0}" = 1 ] && return 0; rel; trap - EXIT; exec 9>&-; }
grep -q '"mirror"' $S/hact2_gate.py || { say "ZZHACT2H_FAIL tree $C12 does not know the mirror"; exit 2; }
until [ -s $H/gate/G-SUITE_$C12.json ]; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_h2.out && { say "ZZHACT2H_FAIL suite"; exit 1; }; sleep 5; done
grep -q '"status": "PASS"' $H/gate/G-SUITE_$C12.json || { say "ZZHACT2H_FAIL suite record"; exit 1; }
inf() { [ -s $I/$2.npz ] || do_ $PY $S/hact2_read.py infer --run $H/runs2/$1 --pack $W2/$3.npz --cells $4 --out $I/$2.npz "${@:5}" >> $W2/log/infer_h2.log 2>&1 || { tail -n 4 $W2/log/infer_h2.log; say "ZZHACT2H_FAIL infer $2"; exit 1; }; }
tab() { local o=$1; shift; local A="" n k; for n in "$@"; do A="$A $n=$I/${n}_d.npz"; done; for n in Ra0 Sa0; do for k in offO offT offS copy swap; do [ -s $I/${n}_d_$k.npz ] && A="$A ${n}_$k=$I/${n}_d_$k.npz"; done; done
  do_ $PY $S/hact2_read.py table --pack $W2/pack2_d.npz --arms PL=$I/PL0_d.npz+$I/PL1_d.npz $A --against planner PL Ma0 Ra0 --by-city --out $W2/$o.json > $W2/$o.txt 2>&1 || { tail -n 3 $W2/$o.txt; say "ZZHACT2H_FAIL table $o"; exit 1; }; }
small() { # small ARM : training, picks, picks on the training scenes, four layouts
  do_ bash $H/run_h2.sh $1 9>&- || { say "ZZHACT2H_FAIL run $1"; exit 1; }
  inf $1 $1_tr4k pack2_tr4k $W2/p1/cells.npy; inf $1 $1v4_d pack2_d $W2/p1/cells.npy --views o,m,a,b; inf $1 $1v4_r1s0 pack2_r1s0 $W2/p_r1/cells.npy --views o,m,a,b; }
say "ZZHACT2H_START commit $C12"; lock
small Ra0; tab READ_S6 Ma0 Da0 Ea0 Ra0 Ra0v4
dec() { if [ -n "${FAKE:-}" ]; then [ $FAKE = ${1:0:1} ] && echo "$FAKE made up VIEWS $([ "${VIEW4:-0}" = 1 ] && echo o,m,a,b || echo o)" || echo "M made up VIEWS o"; else $PY $H/decide.py s6 $W2/READ_S6.json $1; fi; }
r=$(dec Ra0) || { say "ZZHACT2H_FAIL decide"; exit 1; }; say "ZZHACT2H_RA0 $r"; f=${r%% *}
[ "${DRY:-0}" = 1 ] || say "ZZHACT2H_BY_HEART $($PY $H/gapgen.py Ma0 Ra0 | tr '\n' '|' | cut -c1-1500)"
if [ "$f" != R ]; then                                                       # Sa0 only if dropout held the learning back
  if [ -n "${FAKE:-}" ]; then l=$([ $FAKE = S ] && echo 6.0 || echo 4.0); else l=$($PY $H/gapgen.py Ra0 | sed -n 's/^  Ra0 .* left \([0-9.]*\) NC.*/\1/p' | head -n 1); fi; say "ZZHACT2H_LEFT $l points left by Ra0 on its training scenes"
  if awk "BEGIN{exit !($l > 5.5)}"; then small Sa0; tab READ_S6 Ma0 Da0 Ea0 Ra0 Ra0v4 Sa0 Sa0v4; r=$(dec Sa0) || { say "ZZHACT2H_FAIL decide"; exit 1; }; say "ZZHACT2H_SA0 $r"; f=${r%% *}; fi
fi; free
V=$(echo "$r" | sed -n 's/.*VIEWS \([a-z,]*\).*/\1/p'); V=${V:-o}
[ $f = M ] && { V=o; do_ cp $H/COMMIT.d6e325d1e70c $H/COMMIT; }              # the paused run of the parent goes on in its own tree
[ "${DRY:-0}" = 1 ] || echo $V > $H/VIEWS_H2; say "ZZHACT2H_RECIPE ${f}f views $V"
do_ bash $H/chain_full.sh ${f}f0 || { say "ZZHACT2H_FAIL full seed 0"; exit 1; }
say "ZZHACT2H_FULL0 ${f}f0 is read"
do_ bash $H/chain_full.sh ${f}f0 ${f}f1 || { say "ZZHACT2H_FAIL full seed 1"; exit 1; }
S=$H/tree_$(cut -c1-12 $H/COMMIT)/stack/scripts
if [ "${DRY:-0}" = 1 ]; then rc=${BAR3:-1}; else q=$($PY $H/nt2_bar3.py $S ${f}f0 ${f}f1 2>&1); rc=$?; say "$(echo "$q" | tail -n 1 | cut -c1-900)"; fi
[ $rc = 0 ] || { say "ZZHACT2H_NO_NAVTEST bar 3 does not hold (rc $rc)"; exit 0; }
lock; do_ bash $H/nt2_prep.sh cells packs 9>&- && do_ bash $H/nt2_read.sh ${f}f0 ${f}f1 9>&- && say "ZZHACT2H_NAVTEST_READ" || { say "ZZHACT2H_NAVTEST_STOPPED"; exit 1; }
