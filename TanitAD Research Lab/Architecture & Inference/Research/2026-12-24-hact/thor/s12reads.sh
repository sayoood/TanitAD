#!/bin/bash
# side reads of Xf0 against its twin Bf0, the form before (Tf0) and PL; stored picks only, no GPU
cd /home/nvidia/hact; . /home/nvidia/hact/env.sh; export TREE_LAUNCH SC OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
O=work2/s12r; mkdir -p $O; P="nice -n 12 $PY"; W2=$H/work2; I=$W2/infer; S=$H/tree_0288f41cbf23/stack/scripts
($P fam2.py $O/fam_r1.json PL0:Xf0 Bf0:Xf0 Tf0:Xf0 > $O/fam_r1.txt 2>&1) &
($P limits.py Bf0 Xf0 > $O/limits.txt 2>&1) &
(A=""; for k in offO offT offS copy swap; do A="$A Xf0_$k=$I/Xf0_d_$k.npz"; done; $P $S/hact2_read.py table --pack $W2/pack2_d.npz --arms Bf0=$I/Bf0_d.npz Xf0=$I/Xf0_d.npz $A --against Xf0 --out $O/levels_d.json > $O/levels_d.txt 2>&1) &
wait; wc -c $O/*; echo S12READS_DONE
