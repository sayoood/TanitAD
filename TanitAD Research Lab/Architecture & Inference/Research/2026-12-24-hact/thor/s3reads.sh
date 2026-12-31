#!/bin/bash
cd /home/nvidia/hact; . /home/nvidia/hact/env.sh; export TREE_LAUNCH SC OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
O=work2/s3r; mkdir -p $O; P="nice -n 15 $PY"
(SET=r1s0 $P rule.py PL0 PL1 Ma0 Na0 Ga0 Ga0/free:PL Ga0/free:Ma0/free > $O/rule_r1.txt 2>&1) &
($P rule.py PL0 PL1 Ma0 Na0 Ga0 Ga0/free:PL Ga0/free:Ma0/free > $O/rule_d.txt 2>&1) &
($P close.py PL0 Ma0 Ga0 > $O/close.txt 2>&1) &
($P honest.py Ma0 Na0 Ga0 > $O/honest.txt 2>&1) &
wait
($P fam2.py $O/fam_r1.json PL0:Ga0 Ma0:Ga0 > $O/fam_r1.txt 2>&1) &
($P duo.py Ma0+Ga0 > $O/duo.txt 2>&1) &
wait
wc -c $O/*; echo S3READS_DONE
