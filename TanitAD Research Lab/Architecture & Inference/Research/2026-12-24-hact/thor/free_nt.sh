#!/bin/bash
# card H-HACT2-20 on the processor: free_nt.sh ARM. Waits until the long run's own navtest read is over and ARM's numbers per picture patch are there, scores in three parts, clears those numbers, then the official scorer and the reading.
A=$1; case $A in Tf0|Zf0) ;; *) echo ZZFREENT_FAIL arm; exit 1;; esac
H=/home/nvidia/hact; cd $H/p; . $H/env.sh; WN=$H/work_nt; O=$WN/official_free; export SC TREE_LAUNCH PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=; P="nice -n 12 $PY -u free_nt.py"; mkdir -p $O; say() { echo "$(date -u +%FT%TZ) $*"; }
sha256sum -c PREREG_HACT2U.md.sha256 || { say ZZFREENT_FAIL card; exit 1; }
until [ -s $WN/p2_$A/cells.npy ] && $PY -c "import json,sys; s=json.load(open('$WN/p2_$A/state.json')); sys.exit(s['n']!=s['done'])" 2>/dev/null; do sleep 60; done
say "ZZFREENT_START $A"; for k in 0 1 2; do [ -s nt_${A}_$k.npz ] || OMP_NUM_THREADS=3 $P score $A $k 3 > nt_${A}_$k.out 2>&1 & done; wait
[ $(ls nt_${A}_[012].npz | wc -l) = 3 ] || { say "ZZFREENT_FAIL score $(tail -qn 1 nt_${A}_?.out | cut -c1-300)"; exit 1; }; say "ZZFREENT_SCORED $A"
OMP_NUM_THREADS=2 PYTHONPATH=/home/nvidia/r8ns/overlay_scipy $P seams $A || { say "ZZFREENT_FAIL seams"; exit 1; }
NX=/home/nvidia/r8ns/code/navtest_read; X=/home/nvidia/r8ns/navtest_read; TAG=hact2free_$A; L=""; for n in P_nts0 B_nts0 B_nts1; do L="$L --arm ${A}$n=$O/${A}$n.seam.npz"; done
( unset PYTHONPATH TANITAD_REPO R8_LAUNCH_TREE R8_EVAL_KIT R8_BATTERY_CODE HACT_LABEL_PYTHON; export OMP_NUM_THREADS=2 PATH=/usr/bin:$PATH
  nice -n 12 python3 $NX/r8nt_score.py jobs --prep $X/prep --scores $O/scores --tag $TAG $L --out $O/jobs_$A.jsonl > $O/jobs_$A.out 2>&1
  nice -n 12 python3 /home/nvidia/navsim-thor/code/thor/thor_pool.py --jobs $O/jobs_$A.jsonl --state $O/pool_$A.json --max-jobs 4 > $O/pool_$A.out 2>&1
  nice -n 12 python3 $NX/r8nt_score.py finalize --prep $X/prep --scores $O/scores --tag $TAG $L --order-ref $X/controls/STOP_navtest.csv > $O/finalize_$A.out 2>&1 )
for n in P_nts0 B_nts0 B_nts1; do l=r8nt_${TAG}_${A}$n; grep -q '"status": *"PASS"' $O/scores/$l/$l.counts.json 2>/dev/null || { tail -n 3 $O/pool_$A.out $O/finalize_$A.out; say "ZZFREENT_FAIL official $l"; exit 1; }; cp $O/scores/$l/$l.csv $O/${A}$n.csv; done; say ZZFREENT_OFFICIAL
# the numbers per picture patch (made again by nt2_prep.sh) go when the queue's own read is over, so that the next training has room; one file each, by its full name
clear() { [ -e "$1" ] || return 0; echo "$(date -u +%FT%TZ) $(du -h "$1" | cut -f1) $1 (made again by nt2_prep.sh)" >> $H/sim/DELETIONS.log; rm -f "$1"; }
until grep -qE "ZZSIMRUN_NAVTEST_(READ|STOPPED)|ZZSIMRUN_NO_NAVTEST" $H/chain_sim.out; do sleep 30; done
case $A in Tf0) clear /home/nvidia/hact/work_nt/p2_Tf0/state.json; clear /home/nvidia/hact/work_nt/p2_Tf0/cells.npy; clear /home/nvidia/hact/work_nt/p2/state.json; clear /home/nvidia/hact/work_nt/p2/cells.npy;; Zf0) clear /home/nvidia/hact/work_nt/p2_Zf0/state.json; clear /home/nvidia/hact/work_nt/p2_Zf0/cells.npy;; esac
OMP_NUM_THREADS=2 $P read $A > nt_${A}_read.out 2>&1; tail -n 1 nt_${A}_read.out; grep -q ZZFREENTREAD nt_${A}_read.out && say ZZFREENT_DONE || say ZZFREENT_FAIL read
