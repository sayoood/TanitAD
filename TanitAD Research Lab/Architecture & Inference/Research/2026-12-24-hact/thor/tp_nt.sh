#!/bin/bash
# card H-HACT2-27 on the processor: tp_nt.sh. Waits until the picture numbers of Tp0 are there (tp_nt_gpu.sh), scores in three parts, clears those numbers, then the official scorer and the reading. Resumable: a part that is there is not made again.
A=Tp0; H=/home/nvidia/hact; cd $H/p; . $H/env.sh; WN=$H/work_nt; O=$WN/official_free; export SC TREE_LAUNCH PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=; P="nice -n 12 $PY -u tp_nt.py"; mkdir -p $O; say() { echo "$(date -u +%FT%TZ) $*"; }
sha256sum -c PREREG_HACT2AB.md.sha256 || { say ZZTPNT_FAIL card; exit 1; }; [ -s $H/GO_TPNT_20261229.txt ] || { say ZZTPNT_NO_GO; exit 2; }
grep -q '"fine": true' ntr1_${A}_same.json || { say ZZTPNT_FAIL control; exit 1; }
if [ $(ls nt_${A}_[012].npz 2>/dev/null | wc -l) != 3 ]; then until [ -s $WN/p2_$A/cells.npy ] && $PY -c "import json,sys; s=json.load(open('$WN/p2_$A/state.json')); sys.exit(s['n']!=s['done'])" 2>/dev/null; do sleep 60; done; fi
say "ZZTPNT_START $A"; for k in 0 1 2; do [ -s nt_${A}_$k.npz ] || OMP_NUM_THREADS=3 $P score $A $k 3 > nt_${A}_$k.out 2>&1 & done; wait
[ $(ls nt_${A}_[012].npz | wc -l) = 3 ] || { say "ZZTPNT_FAIL score $(tail -qn 1 nt_${A}_?.out | cut -c1-300)"; exit 1; }; say "ZZTPNT_SCORED $A"
OMP_NUM_THREADS=2 PYTHONPATH=/home/nvidia/r8ns/overlay_scipy $P seams $A || { say "ZZTPNT_FAIL seams"; exit 1; }
# the picture numbers (made again by tp_nt_gpu.sh) go now, the next training needs the room; one file each, by its full name
for f in /home/nvidia/hact/work_nt/p2_Tp0/cells.npy /home/nvidia/hact/work_nt/p2_Tp0/state.json; do [ -e "$f" ] && { echo "$(date -u +%FT%TZ) $(du -h "$f" | cut -f1) $f (made again by tp_nt_gpu.sh)" >> $H/sim/DELETIONS.log; rm -f -- "$f"; }; done
NX=/home/nvidia/r8ns/code/navtest_read; X=/home/nvidia/r8ns/navtest_read; TAG=hact2tp_$A; L=""; for n in P_nts0 B_nts0 B_nts1; do L="$L --arm ${A}$n=$O/${A}$n.seam.npz"; done
( unset PYTHONPATH TANITAD_REPO R8_LAUNCH_TREE R8_EVAL_KIT R8_BATTERY_CODE HACT_LABEL_PYTHON; export OMP_NUM_THREADS=2 PATH=/usr/bin:$PATH
  nice -n 12 python3 $NX/r8nt_score.py jobs --prep $X/prep --scores $O/scores --tag $TAG $L --out $O/jobs_$A.jsonl > $O/jobs_$A.out 2>&1
  nice -n 12 python3 /home/nvidia/navsim-thor/code/thor/thor_pool.py --jobs $O/jobs_$A.jsonl --state $O/pool_$A.json --max-jobs 4 > $O/pool_$A.out 2>&1
  nice -n 12 python3 $NX/r8nt_score.py finalize --prep $X/prep --scores $O/scores --tag $TAG $L --order-ref $X/controls/STOP_navtest.csv > $O/finalize_$A.out 2>&1 )
for n in P_nts0 B_nts0 B_nts1; do l=r8nt_${TAG}_${A}$n; grep -q '"status": *"PASS"' $O/scores/$l/$l.counts.json 2>/dev/null || { tail -n 3 $O/pool_$A.out $O/finalize_$A.out; say "ZZTPNT_FAIL official $l"; exit 1; }; cp $O/scores/$l/$l.csv $O/${A}$n.csv; done; say ZZTPNT_OFFICIAL
OMP_NUM_THREADS=2 $P read $A > nt_${A}_read.out 2>&1; tail -n 1 nt_${A}_read.out; grep -q ZZTPNTREAD nt_${A}_read.out && say ZZTPNT_DONE || say ZZTPNT_FAIL read
