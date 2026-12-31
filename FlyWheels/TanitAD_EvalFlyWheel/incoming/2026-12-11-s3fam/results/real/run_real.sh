#!/bin/bash
# MM 2026-12-10: WP6's s3fam on the REAL navtest inputs: STRATEGIC + goal-setting cells for the banked R10-SCR reads vs A1X-C (CPU).
export CUDA_VISIBLE_DEVICES=-1 TANITAD_REPO=C:/Users/Admin/wp6 REFE_EVAL_DIR="C:/Users/Admin/wp6/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/eval"
P=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
S=C:/Users/Admin/wp6/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-s3fam/code/s3fam.py
INP=E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz
A=C:/Users/Admin/r10read_dev/a1xc_w/navtest/x4c/navtest/xc/bridge_navtest
H=C:/Users/Admin/r10read_dev/W/r10scr/r10read/r10scr/navtest/rs/bridge_navtest
T=C:/Users/Admin/r10attr_dev/WA/r10read/r10scr_attr/navtest/ra/bridge_navtest
O=C:/Users/Admin/s3fam_real; mkdir -p $O
for s in R8_LEGAL R8_LEGAL_s1; do
  for pair in "heads:$H" "attr:$T"; do
    n=${pair%%:*}; d=${pair#*:}
    echo "== $n $s $(date -u +%FT%TZ)"
    timeout 3600 $P -I $S --inputs $INP --seam-a $A/seam_$s.npz --seam-b $d/seam_$s.npz --name-a A1XC --name-b R10SCR_$n --label "R10-SCR $n minus A1X-C navtest $s step 21837" --out $O/s3fam_${n}_minus_a1xc_$s.json > $O/s3fam_${n}_$s.log 2>&1; echo "rc=$?"; tail -n 2 $O/s3fam_${n}_$s.log | cut -c1-300
  done
done
echo "ZZS3FAM_REAL_END $(date -u +%FT%TZ)"
