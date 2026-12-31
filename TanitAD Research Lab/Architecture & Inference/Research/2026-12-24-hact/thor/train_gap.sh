#!/bin/bash
# own scores of Wa0 on the scenes it was trained on, for the distance between seen and unseen drives. Waits until Ca0's gate is through (its step time must not be disturbed), then about two minutes beside the training.
. /home/nvidia/hact/env.sh; W2=$H/work2; S=$H/tree_beb3523bfc70/stack/scripts; export PYTHONPATH=$H/tree_beb3523bfc70/stack OMP_NUM_THREADS=3
until grep -qs ZZHACT_STEP $H/runs2/Ca0/train.log; do grep -q "ZZHACT2_FAIL\|ZZHACT2_YIELD" $H/chain_h2.out && { echo ZZGAP_FAIL chain; exit 1; }; sleep 10; done
$PY $S/hact2_read.py infer --run $H/runs2/Wa0 --pack $W2/pack2_train.npz --cells $W2/p1/cells.npy --out $W2/infer/Wa0_train.npz && echo ZZGAP_DONE || echo ZZGAP_FAIL infer
