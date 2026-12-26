#!/bin/bash
# older_data.sh TREE : R1's four pictures through the same encoder (GPU, a few minutes beside the training), then every pack with its two older pictures (CPU)
. /home/nvidia/hact/env.sh; W2=$H/work2; F="$PY $H/$1/stack/scripts/hact2_data.py"; WT=/home/nvidia/tanit-astra-research/models/dinov3_l; say() { echo "$(date -u +%FT%TZ) $*"; }
[ -s $W2/p_r1b/state.json ] && grep -q '"done": 4178' $W2/p_r1b/state.json || true
$F feats --out $W2/p_r1b --r1 --back 4 --basis $W2/p1/basis.npz --weights $WT --tap $(cat $H/TAP_H2) > $W2/log/feats_r1b.log 2>&1 || { tail -n 3 $W2/log/feats_r1b.log; say ZZOLDER_FAIL feats; exit 1; }
say "$(tail -n 1 $W2/log/feats_r1b.log)"
one() { OMP_NUM_THREADS=1 $F older --pack $W2/pack2_$1.npz --frames $W2/$2 ${3:+--into $W2/$3} --out $W2/pack2_$1_o.tmp.npz --workers 5 && mv $W2/pack2_$1_o.tmp.npz $W2/pack2_$1_o.npz || { say "ZZOLDER_FAIL $1"; exit 1; }; }
one r1s0 p_r1 p_r1b; one d p1; one tr4k p1; one train p1; one x px; say ZZOLDER_DONE
