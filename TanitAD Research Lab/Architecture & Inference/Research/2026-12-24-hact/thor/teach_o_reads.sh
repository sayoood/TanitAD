#!/bin/bash
# side reads of the teachers Of0, Of1 against their twin Bf0, the form before (Tf0) and PL; stored picks only, no GPU
cd /home/nvidia/hact; . /home/nvidia/hact/env.sh; export TREE_LAUNCH SC OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
O=work2/o_r; mkdir -p $O; P="nice -n 12 $PY"; W2=$H/work2; I=$W2/infer; S=$H/tree_96356c468156/stack/scripts
($P fam2.py $O/fam_r1.json Bf0:Of0 Bf0:Of1 Tf0:Of0 Tf0:Of1 PL0:Of0 PL0:Of1 > $O/fam_r1.txt 2>&1) &
for a in Of0 Of1; do (A=""; for k in offO offT offS copy swap; do A="$A ${a}_$k=$I/${a}_d_$k.npz"; done; $P $S/hact2_read.py table --pack $W2/pack2_d.npz --arms Bf0=$I/Bf0_d.npz $a=$I/${a}_d.npz $A --against $a --out $O/levels_d_$a.json > $O/levels_d_$a.txt 2>&1) & done
wait; wc -c $O/*; echo OREADS_DONE
