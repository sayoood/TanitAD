#!/bin/bash
# free_make.sh: card H-HACT2-25, the training plans of HAct 2's own making and how each of them ends. Detached, resumable: every step leaves its file.
# 1 goals and plans on the graphics card (minutes): asks the running training for its place as the download's planner step does (WANT_OPEN; chain_own3.sh pauses and goes on at the same step), under the machine's lock
# 2 NAVSIM's scorer on 149 plans of each of the 82,977 scenes (processor, niced, hours)   3 one file per pack for the trainer
. /home/nvidia/hact/env.sh; K=$(cd "$(dirname "$0")" && pwd); W2=$H/work2; O=$W2/free; T=$H/tree_8feae46f70b4/stack; WO=$H/WANT_OPEN; WK=${WK:-7}; P=($W2/pack2_train.npz $W2/pack2_x.npz); mkdir -p $O; exec 7> $O/lock; flock -n 7 || { echo "ZZFREEMAKE_FAIL another one runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZFREEMAKE_FAIL $*"; exit 1; }; [ -s $H/GO_OWNPLANS_20261228.txt ] || die "no go"
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; [ "$(cut -d' ' -f1 $WO 2>/dev/null)" = $$ ] && rm -f $WO; }
export PYTHONPATH=$T:$T/scripts PYTHONDONTWRITEBYTECODE=1
if [ ! -s $O/plans_0.npz ] || [ ! -s $O/plans_1.npz ]; then say "ZZFREEMAKE_ASKS for the graphics card"; trap rel EXIT; exec 9>"$LOCKF"; until flock -w 5 9; do [ -s $WO ] || echo "$$ 0 own plans" > $WO; done
  export R7_GPU_LOCK=$W/gpu_token.lock; for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done; [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token
  export R10RL_GPU_LOCK_TOKEN=$TOK; say "ZZFREEMAKE_PLANS"; OMP_NUM_THREADS=3 $PY $K/hact2_free.py plans --run $H/runs2/young_Mf0_7779.pt --packs ${P[0]},${P[1]} --cells $W2/p1/cells.npy,$W2/px/cells.npy --shapes $H/p/fixed2.npz --push 1.23,1.42,1.38,1.25,1.27,1.28 --out $O --device cuda --workers 6 ${PLANS_MORE:-} > $O/plans.out 2>&1 7>&- 9>&- || die "plans: $(tail -n 1 $O/plans.out | cut -c1-300)"
  rel; trap - EXIT; exec 9>&-; say "$(grep ZZFREE_PLANS $O/plans.out | cut -c1-200 | tr '\n' ' ')"; fi
for i in 0 1; do grep -qs ZZFREE_SCORED $O/score_$i.out || nice -n 10 $LPY $K/hact2_free.py score --plans $O/plans_$i.npz --pack ${P[$i]} --metric-cache $MC --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $O/s$i --workers $WK > $O/score_$i.out 2>&1 7>&- || die "score $i: $(tail -n 1 $O/score_$i.out | cut -c1-300)"
  say "$(tail -n 1 $O/score_$i.out)"; [ -s $O/free_$i.npz ] || nice -n 10 $PY $K/hact2_free.py join --plans $O/plans_$i.npz --pack ${P[$i]} --scores $O/s$i --out $O/free_$i.npz --workers 5 > $O/join_$i.out 2>&1 7>&- || die "join $i: $(tail -n 1 $O/join_$i.out | cut -c1-300)"; say "$(tail -n 1 $O/join_$i.out)"; done
say ZZFREEMAKE_DONE
