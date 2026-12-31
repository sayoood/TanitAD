cd "E:/Projects/TanitAD-artifacts/vdactrk/tmp/b1/tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe"
export CUDA_VISIBLE_DEVICES=-1
W=E:/Projects/TanitAD-artifacts/vdactrk/tmp/b1/w
for f in test_vdac_gate test_scorer1p6_gate test_safehead_ds test_div_gate test_dose_gate test_field_p7_profile test_rep_gate test_scorerft_profile; do
  C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe $f.py > $W/p2_$f.log 2>&1; echo "$f rc=$?" >> $W/p2_summary.txt
done
C:/Users/Admin/venvs/tanitad/Scripts/python.exe test_safehead_next.py > $W/p2_safehead_next_tanitadpy.log 2>&1; echo "test_safehead_next(tanitad py) rc=$?" >> $W/p2_summary.txt
