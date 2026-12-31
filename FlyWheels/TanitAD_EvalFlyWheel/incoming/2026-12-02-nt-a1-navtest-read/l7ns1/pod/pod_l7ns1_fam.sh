#!/bin/bash
# pod_l7ns1_fam.sh -- L7-NS-1 beside item (PREREG sec. 5): the four families of the q re-ranker's pick vs A1's own pick, against the human log, for the TRAINING-SEED-0 cells at s0 and s1.
# Same as pod_l7ns0_fam.sh (reuses l7ns0_mkseam.py UNCHANGED: it relabels the seam arm 'L7NS0_<arm>'; the families output is named L7NS1 here, the label inside the seam npz is not).
# Needs, in $L7IN (default $X23/l7ns1/read): picks_train0_s0.npz and picks_train0_s1.npz from l7ns1_rerank.py (copied to the pod).  Kit dir (flat) $FHK = /workspace/r8ns/x2x3kit/fanhead
# must hold l7ns0_mkseam.py, fan_headroom.py, paired_families_navsim.py.   BESIDE only, never deciding.
#   bash /workspace/r8ns/x2x3kit/l7ns1/pod_l7ns1_fam.sh [--dry]
# Markers: ZZREFUSE_* | ZZL7NS0SEAM | ZZFAMILIES_FAILED_<sd> | ZZL7NS1_FAM_DONE
set -u
RUNNER=pod_l7ns1_fam
. /workspace/r8ns/x2x3kit/pod_common.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
FHK=${FHK:-$PK/fanhead}; FHD=$X23/fanhead; CH=12478
RB=$FHD/roll_fh$CH/bridge                          # the banked own seams / fans (the q roll's fan equals them bit for bit: Q2)
L7IN=${L7IN:-$X23/l7ns1/read}
OUTD=$L7IN/families
BRIDGE_PY=$C/tree/taniteval/taniteval/bench/navsim/bridge.py
FAM=$FHK/paired_families_navsim.py
echo "pod_l7ns1_fam start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY"
pc_shim
for f in $FHK/l7ns0_mkseam.py $FHK/fan_headroom.py $FAM $BRIDGE_PY $SAMPLE_INP $RB/fan_R8_LEGAL.npz $RB/fan_R8_LEGAL_s1.npz $RB/seam_R8_LEGAL.npz $RB/seam_R8_LEGAL_s1.npz \
         $L7IN/picks_train0_s0.npz $L7IN/picks_train0_s1.npz; do
  pc_need "$f" ZZREFUSE_missing_input
done
pc_do "mkdir -p $OUTD"
FAMPY=$OUTD/paired_families_navsim.l7ns1.py
if [ $DRY = 1 ]; then echo "DRY_CMD: sed -e \"s#^D = .*#D = '$C/tree'#\" $FAM > $FAMPY"; else
  sed -e "s#^D = .*#D = '$C/tree'#" $FAM > $FAMPY
  grep -q "^D = '$C/tree'" $FAMPY || { echo ZZFAIL_families_root_rewrite; exit 20; }
fi
for S in s0:R8_LEGAL s1:R8_LEGAL_s1; do
  sd=${S%%:*}; arm=${S#*:}
  pc_do "$PY $FHK/l7ns0_mkseam.py --fan $RB/fan_$arm.npz --own-seam $RB/seam_$arm.npz --picks $L7IN/picks_train0_$sd.npz --bridge-py $BRIDGE_PY --out $OUTD/seam_L7NS1_$arm.npz > $OUTD/mkseam_$sd.log 2>&1"
  pc_assert_grep 'ZZL7NS0SEAM ' $OUTD/mkseam_$sd.log ZZFAIL_mkseam_$sd
  pc_do "$PY $FAMPY --inputs $SAMPLE_INP --seam-a $RB/seam_$arm.npz --seam-b $OUTD/seam_L7NS1_$arm.npz --name-a OWN_$sd --name-b L7NS1_$sd --label 'L7-NS-1 Stage A q re-ranker pick minus own, train seed 0, $sd (navtrain sample; a pilot, not a navtest number)' --out $OUTD/families_l7ns1_minus_own_$sd.json > $OUTD/families_$sd.log 2>&1 || echo ZZFAMILIES_FAILED_$sd"
done
pc_emit "ZZL7NS1_FAM_DONE $(date -u +%FT%TZ)"
pc_end
