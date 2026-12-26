#!/bin/bash
# HAct 2, detached: stage2.sh TAP -> image cells of the first comparison (train, R2, D), R1's own frames, packs, clean-up of the probe files. Then the X plans go on.
. /home/nvidia/hact/env.sh; W2=$H/work2; TAP=$1; F=$H/tree_dev/stack/scripts/hact2_data.py; WT=/home/nvidia/tanit-astra-research/models/dinov3_l
say() { echo "$(date -u +%FT%TZ) $*"; }
echo $TAP > $H/TAP_H2
$PY $F feats --out $W2/p1 --weights $WT --tap $TAP --yield-file $YF > $W2/log/feats_p1.log 2>&1 || { tail -n 3 $W2/log/feats_p1.log; say ZZH2_FAIL_stage2_feats; exit 1; }
say "$(grep -h 'ZZH2_BASIS\|ZZH2_FEATS_DONE' $W2/log/feats_p1.log | tr '\n' ' ')"
$PY $F feats --out $W2/p_r1 --r1 --basis $W2/p1/basis.npz --weights $WT --tap $TAP > $W2/log/feats_r1.log 2>&1 || { tail -n 3 $W2/log/feats_r1.log; say ZZH2_FAIL_stage2_feats_r1; exit 1; }
until grep -q ZZH2_RELABEL_DONE $H/relabel_all.out; do grep -q ZZH2_FAIL $H/relabel_all.out && { say ZZH2_FAIL_stage2_relabel; exit 1; }; [ $((n++ % 2)) = 0 ] && grep -q "ZZH2_RELABEL train ok" $H/relabel_all.out && break; sleep 20; done
bash $H/pack2.sh train --workers 6 > $W2/log/pack2_train.log 2>&1 || { tail -n 3 $W2/log/pack2_train.log; say ZZH2_FAIL_stage2_pack; exit 1; }
say "$(tail -n 1 $W2/log/pack2_train.log | cut -c1-900)"; say ZZH2_STAGE2_DONE
