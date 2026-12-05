#!/bin/bash
# gatek_fam.sh -- pod, MM 2026-12-03: E-GATE-K four families (BESIDE, never deciding; PREREG_A1_GATE_SCALE d449a8fb).
#   For k in {0.5, 2, 4} and inference seeds s0 / s1: seam-a = the registered k = 1 roll (sample/ema12478), seam-b = the gk<k> roll.
#   Tool: the families tool exactly as E-NS-HEAD ran it ($X23/fanhead/verdict/paired_families_navsim.fh.py, D rewritten to the tree).
#   Outputs: $X23/gatek/families/families_gk<k>_minus_k1_<sd>.json + .log.  Markers: ZZGKFAM_<k>_<sd> | ZZGKFAM_FAILED_<k>_<sd> | ZZGKFAM_END
#   bash /workspace/r8ns/x2x3kit/gatek/gatek_fam.sh > /home/nvidia/r8ns/nt/x2x3/gatek/gatek_fam.out 2>&1
. /workspace/r8ns/x2x3kit/pod_common.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
pc_shim
FAMPY=$X23/fanhead/verdict/paired_families_navsim.fh.py
OUT=$X23/gatek/families
for f in $FAMPY $SAMPLE_INP $X23/sample/ema12478/bridge/seam_R8_LEGAL.npz $X23/sample/ema12478/bridge/seam_R8_LEGAL_s1.npz; do
  [ -s "$f" ] || { echo "ZZGKFAM_REFUSED missing $f"; exit 9; }
done
grep -q "^D = '$C/tree'" $FAMPY || { echo "ZZGKFAM_REFUSED families tool root not rewritten ($FAMPY)"; exit 9; }
mkdir -p $OUT
for k in 0p5 2 4; do
  for sd in s0 s1; do
    arm=R8_LEGAL; [ $sd = s1 ] && arm=R8_LEGAL_s1
    B=$X23/sample/gk$k/bridge/seam_$arm.npz
    [ -s "$B" ] || { echo "ZZGKFAM_FAILED_${k}_$sd missing $B"; continue; }
    if $PY $FAMPY --inputs $SAMPLE_INP --seam-a $X23/sample/ema12478/bridge/seam_$arm.npz --seam-b $B --name-a K1_$sd --name-b GK${k}_$sd \
        --label "E-GATE-K k=$k minus k=1, $sd (navtrain selection sample; zero training)" --out $OUT/families_gk${k}_minus_k1_$sd.json \
        > $OUT/families_gk${k}_$sd.log 2>&1; then echo "ZZGKFAM_${k}_$sd"; else echo "ZZGKFAM_FAILED_${k}_$sd"; fi
  done
done
echo "ZZGKFAM_END $(date -u +%FT%TZ)"
