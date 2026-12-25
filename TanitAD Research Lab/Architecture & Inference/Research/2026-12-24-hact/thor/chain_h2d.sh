#!/bin/bash
# H-HACT2-3, detached: waits for the read of the imagined arm, trains the arm with room on the better parent, reads it on D, and starts the full run the two cards allow (decide.py holds their rules).
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; O=$H/chain_h2c.out
say() { echo "$(date -u +%FT%TZ) $*"; }
C12=$(cut -c1-12 $H/COMMIT); S=$H/tree_$C12/stack/scripts; grep -q '"w-gap"' $S/hact2_gate.py || { say "ZZHACT2D_FAIL tree"; exit 2; }
until grep -q ZZHACT2B_READ $O; do grep -q ZZHACT2B_FAIL $O && { say "ZZHACT2D_FAIL the chain before"; exit 1; }; sleep 3; done
until [ -s $H/gate/G-SUITE_$C12.json ]; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_h2.out && { say "ZZHACT2D_FAIL suite"; exit 1; }; sleep 5; done
r=$($PY $H/decide.py s2 $W2/READ_S2.json) || { say "ZZHACT2D_FAIL decide s2"; exit 1; }; say "ZZHACT2D_PARENT $r"; set -- $r; x=${1}a0; p=$2; full=$3
exec 9>"$LOCKF"; flock -w 7200 9 || { say "ZZHACT2D_FAIL lock"; exit 14; }; export R7_GPU_LOCK=$W/gpu_token.lock
for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
[ -n "$TOK" ] && [ "$TOK" != NONE ] || { say "ZZHACT2D_FAIL token"; exit 14; }
export R10RL_GPU_LOCK_TOKEN=$TOK; rel() { $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; }; trap rel EXIT
bash $H/run_h2.sh $x 9>&- || { say "ZZHACT2D_FAIL run $x"; exit 1; }
A=""; for k in offO offT offS copy swap; do [ -s $I/${x}_d_$k.npz ] && A="$A ${x}_$k=$I/${x}_d_$k.npz"; done
$PY $S/hact2_read.py table --pack $W2/pack2_d.npz --arms PL=$I/PL0_d.npz+$I/PL1_d.npz Ma0=$I/Ma0_d.npz Na0=$I/Na0_d.npz $x=$I/${x}_d.npz $A --against planner PL Ma0 Na0 $x --by-city --out $W2/READ_S3.json > $W2/READ_S3.txt 2>&1 || { tail -n 3 $W2/READ_S3.txt; say "ZZHACT2D_FAIL table"; exit 1; }
r=$($PY $H/decide.py s3 $W2/READ_S3.json $x $p) || { say "ZZHACT2D_FAIL decide s3"; exit 1; }; say "ZZHACT2D_READ $x against $p: $r"; f=${r%% *}
[ $full = FULL ] || { say "ZZHACT2D_END no full run by the second card"; exit 0; }
rel; trap - EXIT; exec 9>&-; say "ZZHACT2D_FULL $f"; exec bash $H/chain_full.sh $f
