#!/bin/bash
# reh_judges.sh: the function alone() of chain_every.sh with a known answer: the twin's parent Tf0 stands in for "Uf0six" and its second seed Tf1 for "Uf0one"; the reading must give card H-HACT2-25's numbers with the sign turned (P -0.27 [-0.49, -0.09]). Everything in x/fake.
. /home/nvidia/hact/env.sh; R0=$H; P0=$PYTHONPATH; F=$H/x/fake; K=$H/every; T=$H/x/tree_uf; S=$T/stack/scripts; mkdir -p $F/work2/infer $F/work2/free/look; ln -sfn $R0/work $F/work
for s in d r1s0; do ln -sf $R0/work2/pack2_$s.npz $F/work2/; for q in Tp0:Tp0 Uf0six:Tf0 Uf0one:Tf1; do ln -sf $R0/work2/infer/${q#*:}_$s.npz $F/work2/infer/${q%:*}_$s.npz; ln -sf $R0/work2/free/look/${q#*:}_$s.npz $F/work2/free/look/${q%:*}_$s.npz; done; done
W2=$F/work2; export HACT_ROOT=$F CODE=$T; TW=Tp0; FR=$F/work2/free; say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZFAKE_FAIL $*"; exit 1; }
eval "$(sed -n '/^alone() {/,/^  say "\$(tail -n 1 \$o/p' $K/chain_every.sh)"
t=$(date +%s); alone Uf0six; echo "$(( $(date +%s)-t )) s"; alone Uf0one; echo "ZZFAKE_END $(( $(date +%s)-t )) s"
