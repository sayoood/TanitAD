#!/bin/bash
# R10-H s0 vs A1X-C (Thor backend) -- dev box, CPU only. Phases: f_inf | families | read
set -u
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
R=C:/Users/Admin/r10hread_1220
READKIT=$R/tree
INC=$READKIT/FlyWheels/TanitAD_EvalFlyWheel/incoming
KIT=$INC/2026-12-07-r10-arm-read
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
export A1READ_CODE=$INC/2026-12-02-nt-a1-navtest-read/code
B8=$INC/2026-10-19-refcv8-navsim/code/navsim_bars8.py
CI=$READKIT/taniteval/adapters/navsim_ci.py
FAMSRC=$INC/2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py
FAM=$R/paired_families_navsim.readkit.py
CAPL=$INC/2026-12-04-capscorecard/fixtures
K0=E:/Projects/TanitAD-artifacts/mm/x2pod/K0_POD.json
INP=E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz
SEL=$R/inp/SELECTION_A1XC.json
export PYTHONPATH="$(cygpath -w $READKIT/taniteval);${PYTHONPATH:-}"
STEP=21837
XC=$R/pull/a1xc/xc; H=$R/pull/h0/navtest/r3h; OUT=$R/out
ccsv() { echo "$XC/scores_navtest/r8nt_xc_$1/r8nt_xc_$1.csv"; }
acsv() { echo "$H/scores_navtest/r8nt_r3h_$1/r8nt_r3h_$1.csv"; }
mkdir -p $OUT $OUT/families
case $1 in
f_inf)
  $PY -I $KIT/code/r10_read.py f_inf --inputs "$INP" --ctrl-s0 "$(ccsv R8_LEGAL)" --ctrl-s1 "$(ccsv R8_LEGAL_s1)" --ctrl-step $STEP --a1xc-selection "$SEL" --out "$OUT/F_INF_A1XC_THOR.json" --bars8-path "$B8" --ci-path "$CI"; echo "rc=$?";;
families)
  sed "s#^D = \"D:/Projects/TanitAD\"#D = \"$READKIT\"#" "$FAMSRC" > "$FAM"
  for s in R8_LEGAL R8_LEGAL_s1; do
    $PY -I "$FAM" --inputs "$INP" --seam-a "$XC/bridge_navtest/seam_$s.npz" --seam-b "$H/bridge_navtest/seam_$s.npz" --name-a "A1XC_$s" --name-b "R10S3H_$s" \
      --label "R10S3H minus A1X-C navtest $s step $STEP (B_THOR)" --out "$OUT/families/families_R10S3H_minus_A1XC_$s.json"; echo "families $s rc=$?"
  done;;
read)
  $PY -I $KIT/code/r10_read.py read --arm r10s3h --train-seed 0 --inputs "$INP" --arm-s0 "$(acsv R8_LEGAL)" --arm-s1 "$(acsv R8_LEGAL_s1)" \
    --ctrl-s0 "$(ccsv R8_LEGAL)" --ctrl-s1 "$(ccsv R8_LEGAL_s1)" --arm-step $STEP --ctrl-step $STEP --f-inf-file "$OUT/F_INF_A1XC_THOR.json" --a1xc-selection "$SEL" \
    --run-dir "$R/pull/h0/runs/nt-r10s3h-s0" --cap-labels-dir "$CAPL" --k0pod-json "$K0" --families-dir "$OUT/families" --out-dir "$OUT" \
    --a1read-code "$A1READ_CODE" --bars8-path "$B8" --ci-path "$CI"; echo "rc=$?";;
esac
