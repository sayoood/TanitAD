#!/bin/bash
. /home/nvidia/hact/env.sh; W2=$H/work2; export OMP_NUM_THREADS=3
until grep -q "ZZGAP_DONE\|ZZGAP_FAIL" $H/train_gap.out; do sleep 5; done
$PY $H/parts.py Wa0 d $W2/p1/cells.npy $W2/infer/parts_Wa0_d.npz && echo ZZPARTS_DONE || echo ZZPARTS_FAIL
