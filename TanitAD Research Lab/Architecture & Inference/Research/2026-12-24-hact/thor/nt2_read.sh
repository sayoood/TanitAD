#!/bin/bash
# HAct 2 on navtest, step 2: picks of the named arms, the official scorer, the read. nt2_read.sh F0 F1   (the two training seeds of the full arm, e.g. Gf0 Gf1; the joint arm F0j is made from them, each also under the careful rule, F0c F1c F0jc, and nt2_bar3.py says which form is the final one). Needs nt2_prep.sh cells packs, and bar 3 on D and R1, worked out here from the stored picks (nt2_bar3.py).
# NT_REHEARSAL=1: R1 through the same code; its "official" rows are written from its true scores, so the match checks the reader, not the scorer.
. /home/nvidia/hact/env_nt.sh
S=$H/tree_$(cut -c1-12 $H/COMMIT)/stack/scripts; I=$WN/infer; O=$WN/official2; NX=/home/nvidia/r8ns/code/navtest_read; X=/home/nvidia/r8ns/navtest_read; mkdir -p $O $I; [ $# = 2 ] || stop "ZZNT2_FAIL two seeds, please"; J=${1%?}j; V=$(cat $H/VIEWS_H2 2>/dev/null || echo o); VW=(); [ "$V" = o ] || VW=(--views $V)      # as many layouts per scene as on D (PREREG_HACT2G.md, bar 4)
$PY $H/nt2_bar3.py $S "$@" > $WN/log/bar3.log 2>&1; rc=$?; say "$(tail -n 1 $WN/log/bar3.log | cut -c1-600)"; [ $rc = 0 ] || [ $REH = 1 ] || stop "ZZNT2_REFUSE bar 3 does not hold for $*"; FINAL=$(sed -n 's/^ZZNT2_BAR3 [A-Z ]* \([JS]\) \(careful\|built-in\) {.*/\1 \2/p' $WN/log/bar3.log | tail -n 1); [ -n "$FINAL" ] || stop "ZZNT2_FAIL no final arm"
for s in nts0 nts1; do for n in "$@"; do [ -s $I/${n}_$s.npz ] || $PY $S/hact2_read.py infer --run $H/runs2/$n --pack $WN/in2_$s.npz --cells $WN/p2/cells.npy --out $I/${n}_$s.npz "${VW[@]}" >> $WN/log/infer2.log 2>&1 || { tail -n 4 $WN/log/infer2.log; stop "ZZNT2_FAIL infer $n $s"; }; done; bash $H/nt2_forms.sh $I $s "$1" "$2" >> $WN/log/infer2.log 2>&1 || stop "ZZNT2_FAIL forms $s"; done; set -- "$1" "$2" $J "${1}c" "${2}c" ${J}c; say "ZZNT2_PICKS $* final $FINAL layouts $V"
if [ $REH = 0 ]; then
  BR=/home/nvidia/r8ns/nt/thor_read/r10rlv_s0/navtest/rrv; L0=$BR/bridge_navtest/seam_R8_LEGAL.npz; L1=$BR/bridge_navtest/seam_R8_LEGAL_s1.npz; A=""; TAG=hact2_$(echo "$*" | tr -d ' '); EXP=12146
  for n in "$@"; do for s in 0 1; do L=$L0; [ $s = 1 ] && L=$L1; [ -s $O/${n}_nts$s.seam.npz ] || PYTHONPATH=$S/..:/home/nvidia/r8ns/overlay_scipy $PY $S/hact_read.py seam --work $WN --set nts$s --run $n --like $L --taniteval $S/../../taniteval --out $O/${n}_nts$s.seam.npz || stop "ZZNT2_FAIL seam $n $s"; A="$A --arm ${n}_nts$s=$O/${n}_nts$s.seam.npz"; done; done
  ( unset PYTHONPATH TANITAD_REPO R8_LAUNCH_TREE R8_EVAL_KIT R8_BATTERY_CODE HACT_LABEL_PYTHON; export OMP_NUM_THREADS=6 PATH=/usr/bin:$PATH
    python3 $NX/r8nt_score.py jobs --prep $X/prep --scores $O/scores --tag $TAG $A --out $O/jobs.jsonl > $O/jobs.out 2>&1
    python3 /home/nvidia/navsim-thor/code/thor/thor_pool.py --jobs $O/jobs.jsonl --state $O/pool_state.json --max-jobs 4 > $O/pool.out 2>&1
    python3 $NX/r8nt_score.py finalize --prep $X/prep --scores $O/scores --tag $TAG $A --order-ref $X/controls/STOP_navtest.csv > $O/finalize.out 2>&1 )
  for n in "$@"; do for s in nts0 nts1; do l=r8nt_${TAG}_${n}_$s; grep -q '"status": *"PASS"' $O/scores/$l/$l.counts.json 2>/dev/null || { tail -n 3 $O/pool.out $O/finalize.out; stop "ZZNT2_FAIL official $l"; }; cp $O/scores/$l/$l.csv $O/${n}_$s.csv; done; done; say "ZZNT2_OFFICIAL done"
else EXP=2089; $PY $H/nt2_reh_rows.py $WN $S $O "$@" || stop "ZZNT2_FAIL rehearsal rows"; fi
export TREE_LAUNCH SC; $PY $H/nt2_table.py $WN $S $O $EXP $FINAL "$@" > $WN/READ_NT2.txt 2> $WN/log/table2.err || { tail -n 5 $WN/log/table2.err; stop "ZZNT2_FAIL read"; }
head -n 12 $WN/READ_NT2.txt | cut -c1-400; say ZZNT2_READ_DONE
