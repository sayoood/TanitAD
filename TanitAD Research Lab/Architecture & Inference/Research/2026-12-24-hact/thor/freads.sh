#!/bin/bash
# the reads of the full run Mf0 against its small-set twin Ma0 (same recipe, 25,163 instead of 82,977 scenes) and PL; stored picks only, no GPU
cd /home/nvidia/hact; . /home/nvidia/hact/env.sh; export TREE_LAUNCH SC OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
O=work2/s9r; mkdir -p $O; P="nice -n 15 $PY"; W2=$H/work2; I=$W2/infer; S=$H/tree_1b5ed2857ee7/stack/scripts
for s in d r1s0; do $P $S/hact2_read.py table --pack $W2/pack2_$s.npz --arms PL=$I/PL0_$s.npz+$I/PL1_$s.npz Ma0=$I/Ma0_$s.npz Mf0=$I/Mf0_$s.npz --against planner PL Ma0 --by-city --out $O/data_$s.json > $O/data_$s.txt 2>&1; done
(SET=r1s0 $P rule.py PL0 PL1 Ma0 Mf0 Mf0/free:PL Mf0/free:Ma0/free Mf0/rule:Ma0/rule > $O/rule_r1.txt 2>&1) &
($P rule.py PL0 PL1 Ma0 Mf0 Mf0/free:PL Mf0/free:Ma0/free Mf0/rule:Ma0/rule > $O/rule_d.txt 2>&1) &
wait
($P close.py PL0 Ma0 Mf0 > $O/close.txt 2>&1) &
($P honest.py Ma0 Mf0 > $O/honest.txt 2>&1) &
wait
($P fam2.py $O/fam_r1.json PL0:Mf0 Ma0:Mf0 > $O/fam_r1.txt 2>&1) &
($P duo.py Mf0+Ma0 Mf0+Ma0+Ra0 > $O/duo.txt 2>&1) &
wait
wc -c $O/*; echo S9READS_DONE
