#!/bin/bash
# MM 2026-12-11: STRATEGIC family for A1X-C's registered navtest read (A1 minus A0, the X2 read), both inference seeds (CPU).
export CUDA_VISIBLE_DEVICES=-1 TANITAD_REPO=C:/Users/Admin/s3famrun REFE_EVAL_DIR="C:/Users/Admin/s3famrun/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/eval"
P=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
S=C:/Users/Admin/s3famrun/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-s3fam/code/s3fam.py
INP=E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz
A=E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/nt/x2x3/navtest/a0/bridge_navtest
B=E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/nt/x2x3/navtest/a1/bridge_navtest
O=C:/Users/Admin/s3famrun/out; mkdir -p $O
for s in R8_LEGAL R8_LEGAL_s1; do
  timeout 3600 $P -I $S --inputs $INP --seam-a $A/seam_$s.npz --seam-b $B/seam_$s.npz --name-a A0 --name-b A1 --label "A1 minus A0 navtest $s (A1 EMA 12,478, the X2 read)" --out $O/s3fam_a1_minus_a0_$s.json > $O/s3fam_a1_$s.log 2>&1; echo "$s rc=$?"; tail -n 1 $O/s3fam_a1xc_$s.log | cut -c1-200
done
