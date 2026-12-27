#!/bin/bash
# side reads of the joint arm against its twin Tf0 and PL: the four metric families on R1 and what is lost where; stored picks only, no GPU. fam_joint.sh ARM
cd /home/nvidia/hact; . /home/nvidia/hact/env.sh; export TREE_LAUNCH SC OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
N=$1; O=work2/s15r_$N; mkdir -p $O; P="nice -n 12 $PY"
($P fam2.py $O/fam_r1.json PL0:$N Tf0:$N > $O/fam_r1.txt 2>&1; echo "families rc $?") &
($P limits.py Tf0 $N > $O/limits.txt 2>&1; echo "limits rc $?") &
wait; wc -c $O/*; grep -q "." $O/fam_r1.txt
