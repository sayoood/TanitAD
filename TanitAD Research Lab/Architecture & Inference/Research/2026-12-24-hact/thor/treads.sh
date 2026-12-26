#!/bin/bash
# the reads of Tf0 (the picture encoder learns) against the full run Mf0 and PL, before its twin is ready; stored picks only, no GPU
cd /home/nvidia/hact; . /home/nvidia/hact/env.sh; export TREE_LAUNCH SC OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
O=work2/s10r; mkdir -p $O; P="nice -n 15 $PY"; W2=$H/work2; I=$W2/infer; S=$H/tree_1b5ed2857ee7/stack/scripts
for s in d r1s0; do $P $S/hact2_read.py table --pack $W2/pack2_$s.npz --arms PL=$I/PL0_$s.npz+$I/PL1_$s.npz Mf0=$I/Mf0_$s.npz Tf0=$I/Tf0_$s.npz --against planner PL Mf0 --by-city --out $O/data_$s.json > $O/data_$s.txt 2>&1; done
A=""; for k in offO offT offS copy swap; do A="$A Tf0_$k=$I/Tf0_d_$k.npz"; done
$P $S/hact2_read.py table --pack $W2/pack2_d.npz --arms Tf0=$I/Tf0_d.npz $A --against Tf0 --out $O/levels_d.json > $O/levels_d.txt 2>&1
(SET=r1s0 $P rule.py PL0 PL1 Mf0 Tf0 Tf0/free:PL Tf0/free:Mf0/free Tf0/rule:Mf0/rule > $O/rule_r1.txt 2>&1) &
($P rule.py PL0 PL1 Mf0 Tf0 Tf0/free:PL Tf0/free:Mf0/free Tf0/rule:Mf0/rule > $O/rule_d.txt 2>&1) &
wait
($P close.py PL0 Mf0 Tf0 > $O/close.txt 2>&1) &
($P honest.py Mf0 Tf0 > $O/honest.txt 2>&1) &
wait
($P fam2.py $O/fam_r1.json PL0:Tf0 Mf0:Tf0 > $O/fam_r1.txt 2>&1) &
($P duo.py Tf0+Mf0 > $O/duo.txt 2>&1) &
wait
$P gapgen.py Tf0 > $O/by_heart.txt 2>&1; $P limits.py Tf0 > $O/limits.txt 2>&1
wc -c $O/*; echo TREADS_DONE
