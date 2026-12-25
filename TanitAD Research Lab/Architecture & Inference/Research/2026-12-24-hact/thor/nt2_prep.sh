#!/bin/bash
# HAct 2 on navtest, step 1: what every arm needs; nothing is picked or read here. nt2_prep.sh cells (GPU: image cells of the present frame and the one before) | packs (CPU: the answer-free input file, distances to the training scenes).
# NT_REHEARSAL=1: the held-out set R1 through the same code (nt2_rehearse.sh lays it out).
. /home/nvidia/hact/env_nt.sh
S=$H/tree_$(cut -c1-12 $H/COMMIT)/stack/scripts; W2=$H/work2; SITE=$WN/site.json
for w in "$@"; do case $w in
cells) $PY $S/hact2_data.py feats --out $WN/p2 --site $SITE --work $WN --basis $W2/p1/basis.npz --weights /home/nvidia/tanit-astra-research/models/dinov3_l --tap $(cat $H/TAP_H2) --yield-file $YF > $WN/log/feats2.log 2>&1; grep -q ZZH2_FEATS_DONE $WN/log/feats2.log || { tail -n 4 $WN/log/feats2.log; stop "ZZNT2_FAIL cells"; }; say "ZZNT2_CELLS $(tail -n 1 $WN/log/feats2.log)";;
packs) for s in nts0 nts1; do [ -s $WN/in2_$s.npz ] || OMP_NUM_THREADS=2 $PY $H/nt2_pack.py $WN $s $S $SC $TREE_LAUNCH/taniteval > $WN/log/in2_$s.log 2>&1 || { tail -n 4 $WN/log/in2_$s.log; stop "ZZNT2_FAIL pack $s"; }; say "$(tail -n 1 $WN/log/in2_$s.log)"; done
  [ -s $WN/near2.npz ] || $PY $H/nt2_near.py $WN $S > $WN/log/near2.log 2>&1 || { tail -n 4 $WN/log/near2.log; stop "ZZNT2_FAIL near"; }; say "$(tail -n 1 $WN/log/near2.log)";;
*) stop "ZZNT2_FAIL unknown step $w";; esac; done
say ZZNT2_PREP_DONE
