#!/bin/bash
cd /home/nvidia/hact; . /home/nvidia/hact/env.sh; export TREE_LAUNCH SC OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
O=work2/s6r; mkdir -p $O; P="nice -n 15 $PY"
(SET=r1s0 $P rule.py PL0 PL1 Ma0 Ra0 Ra0/free:PL Ra0/free:Ma0/free > $O/rule_r1.txt 2>&1) &
($P rule.py PL0 PL1 Ma0 Ra0 Ra0/free:PL Ra0/free:Ma0/free > $O/rule_d.txt 2>&1) &
($P close.py PL0 Ma0 Ra0 > $O/close.txt 2>&1) &
($P honest.py Ma0 Ra0 > $O/honest.txt 2>&1) &
wait
($P fam2.py $O/fam_r1.json PL0:Ra0 Ma0:Ra0 > $O/fam_r1.txt 2>&1) &
($P duo.py Ma0+Ra0 Ma0+Da0 Ma0+Da0+Ra0 Ma0+Da0+Ea0 Ma0+Da0+Ea0+Ra0 Ma0+Da0+Ea0+Ra0+Ga0 Ma0+Da0+Ea0+Ra0+Ga0+Wa0 > $O/duo.txt 2>&1) &
wait
wc -c $O/*; echo S6READS_DONE
