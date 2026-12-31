#!/bin/bash
# first comparison on D: every arm, its controls, its levels, against planner, PL and each other
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; S=${TREE_H2:-$H/tree_$(cut -c1-12 $H/COMMIT)}/stack/scripts
A=""; for n in Wa0 Ca0; do [ -s $I/${n}_d.npz ] && A="$A $n=$I/${n}_d.npz"; for c in offO offT offS copy swap; do [ -s $I/${n}_d_$c.npz ] && A="$A ${n}_$c=$I/${n}_d_$c.npz"; done; done
$PY $S/hact2_read.py table --pack $W2/pack2_d.npz --arms PL=$I/PL0_d.npz+$I/PL1_d.npz $A --against planner PL Ca0 Wa0 --by-city --out $W2/READ_S1.json > $W2/READ_S1.txt 2>&1; tail -n 60 $W2/READ_S1.txt; cat $W2/wm_Wa0.json 2>/dev/null
