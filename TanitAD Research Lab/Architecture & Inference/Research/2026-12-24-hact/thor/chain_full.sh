#!/bin/bash
# HAct 2, detached: the full runs (83 k scenes). chain_full.sh ARM [ARM ...] (Pf0 Pf1, Mf0 Mf1, Qf0 ...): waits for the pack of X, holds the machine's GPU lock, gate -> training -> picks per arm, then the read on D and on R1 against PL.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; X=$H/chain_x2.out
say() { echo "$(date -u +%FT%TZ) $*"; }
C12=$(cut -c1-12 $H/COMMIT); S=$H/tree_$C12/stack/scripts; [ $# -gt 0 ] || { say "ZZHACT2F_FAIL no arm named"; exit 2; }
until grep -qs ZZH2X_DONE $X; do grep -qs "ZZH2X_FAIL pack" $X && { say "ZZHACT2F_FAIL pack of X"; exit 1; }; sleep 10; done
[ -s $W2/pack2_x.npz ] || { say "ZZHACT2F_FAIL no pack of X"; exit 1; }
exec 9>"$LOCKF"; flock -w 7200 9 || { say "ZZHACT2F_FAIL lock"; exit 14; }
export R7_GPU_LOCK=$W/gpu_token.lock
for k in 1 2 3 4 5 6; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 5; done
[ -n "$TOK" ] && [ "$TOK" != NONE ] || { say "ZZHACT2F_FAIL token (the card is not free)"; exit 14; }
export R10RL_GPU_LOCK_TOKEN=$TOK; trap '$PY -c "import sys; sys.path.insert(0,\"$R7CODE\"); import gpu_lock; gpu_lock.release(\"$TOK\")" >/dev/null 2>&1 9>&-' EXIT
say "ZZHACT2F lock held, commit $C12, arms $*"
bash $H/run_h2.sh "$@" 9>&- || { say "ZZHACT2F_FAIL run"; exit 1; }
for s in d r1s0; do A=""; for n in "$@"; do A="$A $n=$I/${n}_$s.npz"; done
  if [ $s = d ]; then for n in "$@"; do for k in offO offT offS copy swap; do [ -s $I/${n}_d_$k.npz ] && A="$A ${n}_$k=$I/${n}_d_$k.npz"; done; done; fi
  $PY $S/hact2_read.py table --pack $W2/pack2_$s.npz --arms PL=$I/PL0_$s.npz+$I/PL1_$s.npz $A --against planner PL $1 --by-city --out $W2/READ_FULL_$s.json > $W2/READ_FULL_$s.txt 2>&1 || { tail -n 3 $W2/READ_FULL_$s.txt; say "ZZHACT2F_FAIL table $s"; exit 1; }
done
say "ZZHACT2F_READ $*"
