#!/bin/bash
# y3.sh: the full run Mf0 after 3 of its 8 passes (the common start of Tf0 and Bf0), read on D, R1 and the by-heart set with the tools of the other arms. Exploratory: no card names it.
cd /home/nvidia/hact; . /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; S=$H/tree_1b5ed2857ee7/stack/scripts; export OMP_NUM_THREADS=2 PYTHONPATH=$H/tree_1b5ed2857ee7/stack; O=$W2/s11; mkdir -p $O runs2/y3
ln -sf $H/runs2/young_Mf0_7779.pt runs2/y3/final.pt; ln -sf $H/runs2/Mf0/config.json runs2/y3/config.json
for s in d r1s0 tr4k; do c=$W2/p1; [ $s = r1s0 ] && c=$W2/p_r1; [ -s $I/y3_$s.npz ] || nice -n 10 $PY $S/hact2_read.py infer --run $H/runs2/y3 --pack $W2/pack2_$s.npz --cells $c/cells.npy --out $I/y3_$s.npz > $O/infer_$s.log 2>&1 || { tail -n 3 $O/infer_$s.log; echo ZZY3_FAIL $s; exit 1; }; done
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=2; P="nice -n 15 $PY"
($P gapgen.py y3 Mf0 Bf0 Tf0 > $O/by_heart.txt 2>&1) &
for s in d r1s0; do $P $S/hact2_read.py table --pack $W2/pack2_$s.npz --arms y3=$I/y3_$s.npz Mf0=$I/Mf0_$s.npz Bf0=$I/Bf0_$s.npz Tf0=$I/Tf0_$s.npz --against y3 Mf0 Bf0 --by-city --out $O/y3_$s.json > $O/y3_$s.txt 2>&1 & done
($P close.py PL0 Mf0 Bf0 Tf0 > $O/close.txt 2>&1) &
(cd $H; $P fam2.py $O/fam_r1.json Bf0:Tf0 Mf0:Bf0 PL0:Bf0 > $O/fam_r1.txt 2>&1) &
($P duo.py Tf0+Bf0 > $O/duo.txt 2>&1) &
wait; $P limits.py Bf0 > $O/limits.txt 2>&1; wc -c $O/*; echo ZZY3_DONE
