#!/bin/bash
# H-HACT2-6, detached (PREREG_HACT2F.md): the arms on the drive the car makes of a plan, the choice of the recipe, its two full seeds, the choice of the final form, navtest only if bar 3 holds. DRY=1 with FAKE=D|E|M and BAR3=0|1: says what it would do.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; C12=$(cut -c1-12 $H/COMMIT); S=$H/tree_$C12/stack/scripts
say() { echo "$(date -u +%FT%TZ) $*"; }
do_() { if [ "${DRY:-0}" = 1 ]; then say "DRY $*"; else "$@"; fi; }
lock() { [ "${DRY:-0}" = 1 ] && return 0; exec 9>"$LOCKF"; flock -w 7200 9 || { say "ZZHACT2G_FAIL lock"; exit 14; }; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || { say "ZZHACT2G_FAIL token"; exit 14; }; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free() { [ "${DRY:-0}" = 1 ] && return 0; rel; trap - EXIT; exec 9>&-; }
grep -q '"path"' $S/hact2_gate.py || { say "ZZHACT2G_FAIL tree $C12 does not know the drive"; exit 2; }
until [ -s $H/gate/G-SUITE_$C12.json ]; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_h2.out && { say "ZZHACT2G_FAIL suite"; exit 1; }; sleep 5; done
say "ZZHACT2G_START commit $C12"; lock
do_ bash $H/run_h2.sh Da0 9>&- || { say "ZZHACT2G_FAIL run Da0"; exit 1; }
tab() { local o=$1; shift; local A=""; for n in "$@"; do A="$A $n=$I/${n}_d.npz"; done; for n in Da0 Ea0; do for k in offO offT offS copy swap; do [ -s $I/${n}_d_$k.npz ] && A="$A ${n}_$k=$I/${n}_d_$k.npz"; done; done
  do_ $PY $S/hact2_read.py table --pack $W2/pack2_d.npz --arms PL=$I/PL0_d.npz+$I/PL1_d.npz $A --against planner PL Ma0 Da0 --by-city --out $W2/$o.json > $W2/$o.txt 2>&1 || { tail -n 3 $W2/$o.txt; say "ZZHACT2G_FAIL table $o"; exit 1; }; }
tab READ_S5D Ma0 Ga0 Da0; say "ZZHACT2G_DA0 $(grep '^Da0 - Ma0' $W2/READ_S5D.txt | cut -c1-600)"
do_ bash $H/run_h2.sh Ea0 9>&- || { say "ZZHACT2G_FAIL run Ea0"; exit 1; }
tab READ_S5 Ma0 Ga0 Da0 Ea0
if [ -n "${FAKE:-}" ]; then r=$FAKE; else r=$($PY $H/decide.py s5 $W2/READ_S5.json) || { say "ZZHACT2G_FAIL decide"; exit 1; }; fi; say "ZZHACT2G_READ $r"; f=${r%% *}; free
[ $f = M ] && do_ cp $H/COMMIT.d6e325d1e70c $H/COMMIT                      # the paused run of the old recipe goes on in its own tree
do_ bash $H/chain_full.sh ${f}f0 || { say "ZZHACT2G_FAIL full seed 0"; exit 1; }
say "ZZHACT2G_FULL0 ${f}f0 is read"
do_ bash $H/chain_full.sh ${f}f0 ${f}f1 || { say "ZZHACT2G_FAIL full seed 1"; exit 1; }
S=$H/tree_$(cut -c1-12 $H/COMMIT)/stack/scripts
if [ "${DRY:-0}" = 1 ]; then rc=${BAR3:-1}; else q=$($PY $H/nt2_bar3.py $S ${f}f0 ${f}f1 2>&1); rc=$?; say "$(echo "$q" | tail -n 1 | cut -c1-900)"; fi
[ $rc = 0 ] || { say "ZZHACT2G_NO_NAVTEST bar 3 does not hold (rc $rc)"; exit 0; }
lock; do_ bash $H/nt2_prep.sh cells packs 9>&- && do_ bash $H/nt2_read.sh ${f}f0 ${f}f1 9>&- && say "ZZHACT2G_NAVTEST_READ" || { say "ZZHACT2G_NAVTEST_STOPPED"; exit 1; }
