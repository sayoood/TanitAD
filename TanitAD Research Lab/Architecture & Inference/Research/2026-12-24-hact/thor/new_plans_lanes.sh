#!/bin/bash
# new_plans.sh gpu|cpu: plans of HAct 2's own making for the 63,135 new moments (card H-HACT2-21), as free_make.sh made them for the other scenes, but in GN parts: the numbers of all pictures and all scoring records do not fit on the disk.
#   gpu: per part, once its pictures are there (open/keep/PART_<k>.ok, written after the checksums): list -> encoder numbers -> goals and plans; asks a running training for its place (WANT_OPEN), under the machine's lock; the numbers go
#   cpu: per part, once its plans are there: scoring records -> NAVSIM's scorer -> labels; the records go. At the end one file for the trainer, in the order of pack2_o.npz: work2/free/free_2.npz
# Detached, resumable: every step leaves its file. DRY=1 says what is there. Needs the go file.
. /home/nvidia/hact/env.sh > /dev/null 2>&1; W2=$H/work2; O=$H/open/new; T=${NTREE:-$H/tree_cd05c178e667}/stack; S=$T/scripts; WO=$H/WANT_OPEN; GN=${GN:-8}; GO=$H/GO_NEWMOMENTS.txt; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; MODE=${1:?gpu or cpu}; cd $H || exit 1
export PYTHONPATH=$T:$S PYTHONDONTWRITEBYTECODE=1; say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZNEWPLANS_FAIL $*"; exit 1; }
part() { ls $H/open/keep/*.done | xargs -n 1 basename | sed 's/.done//' | sort | awk -v k=$1 -v g=$GN '{a[NR]=$1} END {for (i=int(NR*k/g)+1; i<=int(NR*(k+1)/g); i++) print a[i]}' | paste -sd,; }
[ "${2:-}" = names ] && { part $3; exit 0; }
if [ "${DRY:-0}" = 1 ]; then for ((k = 0; k < GN; k++)); do echo "part $k: $(part $k | tr ',' '\n' | wc -l) archives, pictures $([ -e $H/open/keep/PART_$k.ok ] && echo there || echo missing), plans $([ -s $O/g$k/plans_0.npz ] && echo there || echo missing), labels $([ -s $O/g$k/free.npz ] && echo there || echo missing)"; done; for x in $GO $H/runs2/young_Mf0_7779.pt $H/p/fixed2.npz $W2/p1/basis.npz $ENC/model.safetensors $S/hact2_free.py $W2/pack2_o.npz; do [ -e $x ] && echo "there $x" || echo "MISSING $x"; done; exit 0; fi
[ -s $GO ] || die "no go"; mkdir -p $O; exec 7> $O/lock.$MODE${LANE:-}; flock -n 7 || die "another one runs"
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; [ "$(cut -d' ' -f1 $WO 2>/dev/null)" = $$ ] && rm -f $WO; exec 9>&-; }
lock() { exec 9>"$LOCKF"; until flock -w 5 9; do [ -s $WO ] || echo "$$ 0 own plans of the new moments" > $WO; done; export R7_GPU_LOCK=$W/gpu_token.lock
  for q in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done; [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; }
if [ $MODE = gpu ]; then trap rel EXIT; for ((k = 0; k < GN; k++)); do G=$O/g$k; [ -s $G/plans_0.npz ] && continue; mkdir -p $G/c $G/l; until [ -e $H/open/keep/PART_$k.ok ]; do sleep 20; done
    until [ "$(df --output=avail -BG /home | tail -n 1 | tr -dc 0-9)" -ge 9 ]; do sleep 60; done
    [ -s $G/pack.npz ] || CUDA_VISIBLE_DEVICES= $PY $S/hact2_data.py join --real --only $(part $k) --parts $H/open/keep --out $G/pack.npz --cells $G/l --like $W2/p1/cells.npy --keep-out $W2/pack2_d.npz,$W2/pack2_r1s0.npz --beside $W2/pack2_train.npz,$W2/pack2_x.npz > $G/join.out 2>&1 || die "join $k: $(tail -n 1 $G/join.out | cut -c1-300)"
    cp $G/l/frames.json $G/c/frames.json; lock; t=$SECONDS; say "ZZNEWPLANS_PART $k on the graphics card"
    $PY $S/hact2_data.py feats --out $G/c --basis $W2/p1/basis.npz --weights $ENC --tap $(cat $H/TAP_H2) --workers 6 > $G/feats.out 2>&1 7>&- 9>&- || die "numbers $k: $(tail -n 1 $G/feats.out | cut -c1-300)"
    OMP_NUM_THREADS=3 $PY $S/hact2_free.py plans --run $H/runs2/young_Mf0_7779.pt --packs $G/pack.npz --cells $G/c/cells.npy --shapes $H/p/fixed2.npz --push 1.23,1.42,1.38,1.25,1.27,1.28 --out $G --device cuda --workers 6 > $G/plans.out 2>&1 7>&- 9>&- || die "plans $k: $(tail -n 1 $G/plans.out | cut -c1-300)"
    rel; rm -f "${G:?}/c/cells.npy"; say "ZZNEWPLANS_PLANS $k in $((SECONDS-t)) s: $(grep ZZFREE_PLANS $G/plans.out | cut -c1-240)"; done; say ZZNEWPLANS_GPU_DONE; exit 0; fi
export CUDA_VISIBLE_DEVICES= LANE; for k in ${KS:?the parts of this lane}; do G=$O/g$k; [ -s $G/free.npz ] && continue; until [ -s $G/plans_0.npz ]; do sleep 20; done; t=$SECONDS
  $PY -c "import json, sys, numpy as np; z = np.load(sys.argv[1]); t = z['token'].astype(str).tolist(); json.dump({'status': 'FIXED', 'tokens': t, 'count': len(t), 'token_log': dict(zip(t, z['log'].astype(str).tolist()))}, open(sys.argv[2], 'w'))" $G/pack.npz $G/sample.json || die "sample $k"
  grep -qs ZZMC_DONE $G/mc.out || bash $H/open/new_mc_lane.sh $G/sample.json $G/mc ${MCN:-5} > $G/mc.out 2>&1 7>&- ; grep -q ZZMC_DONE $G/mc.out || die "records $k: $(tail -n 1 $G/mc.out | cut -c1-300)"; say "ZZNEWPLANS_RECORDS $k $(tail -n 1 $G/mc.out), $((SECONDS-t)) s"
  grep -qs ZZFREE_SCORED $G/score.out || nice -n 10 $LPY $S/hact2_free.py score --plans $G/plans_0.npz --pack $G/pack.npz --metric-cache $G/mc --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $G/s --workers ${WK:-7} > $G/score.out 2>&1 7>&- || die "score $k: $(tail -n 1 $G/score.out | cut -c1-300)"
  r=$($PY $H/more/ref_fix.py find $G 2>&1 | tail -n 1); case "$r" in "ZZREF_FOUND 0") ;; "ZZREF_FOUND "*) rm -rf "${G:?}/fix/mc" "${G:?}/fix/mc.work" "${G:?}/fix/s"; bash $H/open/new_mc_lane.sh $G/fix/ref.json $G/fix/mc 1 > $G/fix/mc.out 2>&1 7>&-; grep -q ZZMC_DONE $G/fix/mc.out || die "references $k, records: $(tail -n 1 $G/fix/mc.out | cut -c1-300)"
      nice -n 10 $LPY $S/hact2_free.py score --plans $G/fix/plans_0.npz --pack $G/fix/pack.npz --metric-cache $G/fix/mc --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $G/fix/s --workers 2 > $G/fix/score.out 2>&1 7>&- || die "references $k, score: $(tail -n 1 $G/fix/score.out | cut -c1-300)"
      r=$($PY $H/more/ref_fix.py apply $G 2>&1 | tail -n 1); case "$r" in ZZREF_FIXED*) say "ZZNEWPLANS_REFERENCES $k $r"; rm -rf "${G:?}/fix/mc" "${G:?}/fix/mc.work";; *) die "references $k: ${r:0:400}";; esac;; *) die "references $k: ${r:0:400}";; esac
  nice -n 10 $PY $S/hact2_free.py join --plans $G/plans_0.npz --pack $G/pack.npz --scores $G/s --out $G/free.npz --workers 5 > $G/labels.out 2>&1 7>&- || die "labels $k: $(tail -n 1 $G/labels.out | cut -c1-300)"
  rm -rf "${G:?}/mc" "${G:?}/mc.work"; say "ZZNEWPLANS_LABELS $k in $((SECONDS-t)) s: $(tail -n 1 $G/labels.out | cut -c1-300)"; done
[ "${JOIN:-0}" = 1 ] || { say "ZZNEWPLANS_LANE_END ${LANE:-} $KS"; exit 0; }
for ((k = 0; k < GN; k++)); do until [ -s $O/g$k/free.npz ]; do sleep 20; done; done
$PY - $O $GN $W2 <<'PY' || die "one file"
import os, sys
import numpy as np
O, n, W = sys.argv[1], int(sys.argv[2]), sys.argv[3]; F = [np.load(f"{O}/g{k}/free.npz") for k in range(n)]; P = np.load(W + "/pack2_o.npz"); m = [len(f["token"]) for f in F]; out = {}
for k in F[0].files:
    v = [f[k] for f in F]
    if v[0].ndim and all(len(x) == c for x, c in zip(v, m)): out[k] = np.concatenate(v)
    else: assert all(np.array_equal(x, v[0]) for x in v), k; out[k] = v[0]
assert np.array_equal(out["token"], P["token"]), "another order than the pack"
np.savez(W + "/free/free_2.part.npz", **out); os.replace(W + "/free/free_2.part.npz", W + "/free/free_2.npz"); print("ZZNEWPLANS_ONE", len(out["token"]), sorted(out))
PY
say ZZNEWPLANS_DONE
