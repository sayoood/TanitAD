#!/bin/bash
# H-HACT2-8, detached (PREREG_HACT2H.md): La0 (the parent that also reads the pictures of 1.0 and 1.5 s ago), its read against Ma0, the recipe, the two full seeds, the choice of the final form, navtest only if bar 3 holds. DRY=1 with FAKE=L|M and BAR3=0|1: says what it would do.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; C12=$(cut -c1-12 $H/COMMIT); S=$H/tree_$C12/stack/scripts
say() { echo "$(date -u +%FT%TZ) $*"; }
do_() { if [ "${DRY:-0}" = 1 ]; then say "DRY $*"; else "$@"; fi; }
lock() { [ "${DRY:-0}" = 1 ] && return 0; exec 9>"$LOCKF"; flock -w 7200 9 || { say "ZZHACT2I_FAIL lock"; exit 14; }; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || { say "ZZHACT2I_FAIL token"; exit 14; }; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free() { [ "${DRY:-0}" = 1 ] && return 0; rel; trap - EXIT; exec 9>&-; }
grep -q '"older"' $S/hact2_gate.py || { say "ZZHACT2I_FAIL tree $C12 does not know the older pictures"; exit 2; }
for q in train x d r1s0 tr4k; do [ -s $W2/pack2_${q}_o.npz ] || { say "ZZHACT2I_FAIL no pack ${q}_o"; exit 2; }; done
until [ -s $H/gate/G-SUITE_$C12.json ]; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_h2.out && { say "ZZHACT2I_FAIL suite"; exit 1; }; sleep 5; done
grep -q '"status": "PASS"' $H/gate/G-SUITE_$C12.json || { say "ZZHACT2I_FAIL suite record"; exit 1; }
say "ZZHACT2I_START commit $C12"; lock
do_ bash $H/run_h2.sh La0 9>&- || { say "ZZHACT2I_FAIL run La0"; exit 1; }
[ -s $I/La0_tr4k.npz ] || do_ $PY $S/hact2_read.py infer --run $H/runs2/La0 --pack $W2/pack2_tr4k_o.npz --cells $W2/p1/cells.npy --out $I/La0_tr4k.npz >> $W2/log/infer_h2.log 2>&1 || { say "ZZHACT2I_FAIL infer La0_tr4k"; exit 1; }
A=""; for n in Ma0 La0; do A="$A $n=$I/${n}_d.npz"; done; for k in offO offT offS copy swap; do A="$A La0_$k=$I/La0_d_$k.npz"; done
do_ $PY $S/hact2_read.py table --pack $W2/pack2_d.npz --arms PL=$I/PL0_d.npz+$I/PL1_d.npz $A --against planner PL Ma0 La0 --by-city --out $W2/READ_S8.json > $W2/READ_S8.txt 2>&1 || { say "ZZHACT2I_FAIL table"; exit 1; }
if [ "${DRY:-0}" = 1 ]; then f=${FAKE:-M}; else $PY $H/older_read.py La0 Ma0 $W2/READ_OLDER.json > $W2/READ_OLDER.txt 2>&1 || { tail -n 3 $W2/READ_OLDER.txt; say "ZZHACT2I_FAIL read"; exit 1; }; r=$(tail -n 1 $W2/READ_OLDER.txt); say "ZZHACT2I_LA0 $r"; f=$(echo "$r" | sed -n 's/^ZZOLDER_READ \([LM]\) .*/\1/p')
  say "ZZHACT2I_BY_HEART $($PY $H/gapgen.py Ma0 La0 2>&1 | tr '\n' '|' | cut -c1-1500)"; fi
[[ $f = [LM] ]] || { say "ZZHACT2I_FAIL no recipe"; exit 1; }; free
[ $f = M ] && do_ cp $H/COMMIT.d6e325d1e70c $H/COMMIT                        # the paused run of the parent goes on in its own tree
say "ZZHACT2I_RECIPE ${f}f"
do_ bash $H/chain_full.sh ${f}f0 || { say "ZZHACT2I_FAIL full seed 0"; exit 1; }
say "ZZHACT2I_FULL0 ${f}f0 is read"
do_ bash $H/chain_full.sh ${f}f0 ${f}f1 || { say "ZZHACT2I_FAIL full seed 1"; exit 1; }
S=$H/tree_$(cut -c1-12 $H/COMMIT)/stack/scripts
if [ "${DRY:-0}" = 1 ]; then rc=${BAR3:-1}; else q=$($PY $H/nt2_bar3.py $S ${f}f0 ${f}f1 2>&1); rc=$?; say "$(echo "$q" | tail -n 1 | cut -c1-900)"; fi
[ $rc = 0 ] || { say "ZZHACT2I_NO_NAVTEST bar 3 does not hold (rc $rc)"; exit 0; }
lock; do_ bash $H/nt2_prep.sh cells packs 9>&- && do_ bash $H/nt2_read.sh ${f}f0 ${f}f1 9>&- && say "ZZHACT2I_NAVTEST_READ" || { say "ZZHACT2I_NAVTEST_STOPPED"; exit 1; }
