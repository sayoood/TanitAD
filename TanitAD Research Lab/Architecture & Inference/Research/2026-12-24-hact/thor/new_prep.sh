#!/bin/bash
# new_prep.sh: the 63,135 new moments (card H-HACT2-21) as one more pack, on the processor only, niced, beside the running training: join -> level labels -> list of road users behind (no side pictures exist for them)
. /home/nvidia/hact/env.sh; cd $H; T=$H/tree_1f86564b295d/stack; S=$T/scripts; W2=$H/work2; O=$H/open; Q=$O/new; mkdir -p $Q $Q/none; export PYTHONPATH=$T:$S:$PYTHONPATH PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZNEW_FAIL $*"; exit 1; }
[ "$(ls $O/keep/*.pack.npz | wc -l)" = 178 ] || die "label packs: $(ls $O/keep/*.pack.npz | wc -l) of 178"
[ -s $W2/pack2_o.npz ] || nice -n 15 $PY $S/hact2_data.py join --real --parts $O/keep --out $W2/pack2_o.npz --cells $W2/po --like $W2/p1/cells.npy --keep-out $W2/pack2_d.npz,$W2/pack2_r1s0.npz --beside $W2/pack2_train.npz,$W2/pack2_x.npz > $Q/join.out 2>&1 || die "join: $(tail -n 1 $Q/join.out | cut -c1-300)"
say "$(tail -n 1 $Q/join.out)"
{ [ -s $W2/lev/lev_o.npz ] || OMP_NUM_THREADS=1 PYTHONPATH=$T:/home/nvidia/navsim-thor/code/stubs nice -n 15 $LPY $S/hact2_levels.py build --pack $W2/pack2_o.npz --logs /home/nvidia/r8ns/navtrain/navsim_logs/trainval --maps /home/nvidia/r8ns/navtrain/nsdata/maps --out $W2/lev/lev_o.npz --workers 4 > $Q/lev.out 2>&1 || say "ZZNEW_FAIL levels: $(tail -n 1 $Q/lev.out | cut -c1-300)"; } &
{ [ -s $W2/around_o.npz ] || nice -n 15 $PY $H/tree_nf/stack/scripts/hact2_around.py list --front-only --pack $W2/pack2_o.npz --out $W2/around_o.npz --jobs 2 > $Q/around.out 2>&1 || say "ZZNEW_FAIL around: $(tail -n 1 $Q/around.out | cut -c1-300)"; } &
wait; say "$(tail -n 1 $Q/around.out | cut -c1-900)"; [ -s $W2/lev/lev_o.npz ] && [ -s $W2/around_o.npz ] && say "ZZNEW_DONE $(du -cm $W2/pack2_o.npz $W2/lev/lev_o.npz $W2/around_o.npz $W2/po | tail -n 1 | cut -f1) MB, $(df --output=avail -BG /home | tail -n 1 | tr -d ' ') free"
