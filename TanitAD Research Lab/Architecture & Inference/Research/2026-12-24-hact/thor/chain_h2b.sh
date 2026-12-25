#!/bin/bash
# H-HACT2-2, detached: waits until the first pair is read, keeps the GPU lock for my jobs, then Qa0 and Na0, the card's choice of the teaching, the imagined twin of the better one, and the read on D.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer
say() { echo "$(date -u +%FT%TZ) $*"; }
C12=$(cut -c1-12 $H/COMMIT); S=$H/tree_$C12/stack/scripts; [ -s "$H/tree_$C12/stack/scripts/hact2_gate.py" ] && grep -q '"w-sel"' $S/hact2_gate.py || { say "ZZHACT2B_FAIL tree"; exit 2; }
until grep -q ZZHACT2_STAGE1_READ $H/chain_h2.out; do grep -q "ZZHACT2_FAIL\|ZZHACT2_YIELD" $H/chain_h2.out && { say "ZZHACT2B_FAIL first chain"; exit 1; }; sleep 3; done
exec 9>"$LOCKF"; flock -w 600 9 || { say ZZHACT2B_FAIL lock; exit 14; }
own=$(pgrep -f "hact_fan.py|fans_x2.sh" | wc -l); say "ZZHACT2B lock held, commit $C12, $own processes of my data job beside"
export R7_GPU_LOCK=$W/gpu_token.lock
for k in 1 2 3 4 5 6; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 5; done
[ -n "$TOK" ] && [ "$TOK" != NONE ] || { say "ZZHACT2B_FAIL token (the card must be free of other jobs, mine too, for a moment: YIELD_X)"; exit 14; }
export R10RL_GPU_LOCK_TOKEN=$TOK; trap '$PY -c "import sys; sys.path.insert(0,\"$R7CODE\"); import gpu_lock; gpu_lock.release(\"$TOK\")" >/dev/null 2>&1 9>&-' EXIT
bash $H/run_h2.sh Qa0 Na0 9>&- || { say "ZZHACT2B_FAIL run"; exit 1; }
tab() { $PY $S/hact2_read.py table --pack $W2/pack2_d.npz --arms "$@"; }
tab PL=$I/PL0_d.npz+$I/PL1_d.npz Qa0=$I/Qa0_d.npz Na0=$I/Na0_d.npz --against planner PL Qa0 --by-city --out $W2/READ_S2_TEACH.json > $W2/READ_S2_TEACH.txt 2>&1 || { tail -n 3 $W2/READ_S2_TEACH.txt; say "ZZHACT2B_FAIL table"; exit 1; }
n=$($PY -c "
import json; l=json.load(open('$W2/READ_S2_TEACH.json'))['level']; q,n=l['Qa0']['PDMS'][0],l['Na0']['PDMS'][0]; print('Ma0' if n-q>=0.44 else 'Pa0', q, n)"); say "ZZHACT2B_TEACHING $n"
w=${n%% *}; c=Qa0; [ $w = Ma0 ] && c=Na0
bash $H/run_h2.sh $w 9>&- || { say "ZZHACT2B_FAIL run $w"; exit 1; }
A=""; for x in $w $c; do for k in offO offT offS copy swap; do [ -s $I/${x}_d_$k.npz ] && A="$A ${x}_$k=$I/${x}_d_$k.npz"; done; done
tab PL=$I/PL0_d.npz+$I/PL1_d.npz $w=$I/${w}_d.npz $c=$I/${c}_d.npz $A --against planner PL $c $w --by-city --out $W2/READ_S2.json > $W2/READ_S2.txt 2>&1 || { tail -n 3 $W2/READ_S2.txt; say "ZZHACT2B_FAIL table"; exit 1; }
say "ZZHACT2B_READ $w against $c"
