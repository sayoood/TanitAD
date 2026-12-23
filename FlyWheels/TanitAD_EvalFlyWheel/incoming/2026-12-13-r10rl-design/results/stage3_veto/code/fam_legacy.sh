#!/bin/bash
# fam_legacy.sh -- the shared reader's own family step (paired_families_navsim.py), which failed because the small reader export has no taniteval/tools.  Same program, rooted at the b941030d launch tree (read only).  Then the verdict read again.  CPU, nice 19.
set -u; K=/home/nvidia/r8ns/nt/r10rl_kit/s3read_01ea14c6; T=/home/nvidia/r8ns/nt/launch_tree_r10rl_b941030da7dc; INC=$K/tree/FlyWheels/TanitAD_EvalFlyWheel/incoming; TR=/home/nvidia/r8ns/nt/thor_read
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 PYTHONPATH=$T/stack:$T/stack/scripts:$T/taniteval:$T/taniteval/tools
sed "s#^D = \"D:/Projects/TanitAD\"#D = \"$T\"#" $INC/2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py > $K/pf2.py; grep -n "^D = " $K/pf2.py
cp $K/out/R10_R10RLV_S0_VERDICT.json $K/out/VERDICT_first_read.json
for s in R8_LEGAL R8_LEGAL_s1; do
  nice -n 19 /home/nvidia/venvs/tanitad-train/bin/python $K/pf2.py --inputs /home/nvidia/r8ns/navtest/inputs/navtest_inputs.json.gz --seam-a $TR/a1xc/navtest/xc/bridge_navtest/seam_$s.npz --seam-b $TR/r10rlv_s0/navtest/rrv/bridge_navtest/seam_$s.npz \
    --name-a A1XC_$s --name-b R10RLV_$s --label "R10-RL veto-only minus A1X-C navtest $s (RL update 356 vs A1X-C EMA 21837, Thor)" --out $K/out/families/families_R10RLV_minus_A1XC_$s.json > $K/out/families_$s.log 2>&1; echo "families $s rc=$?"; tail -n 2 $K/out/families_$s.log | cut -c1-300
done
rm -f $K/out/R10_R10RLV_S0_VERDICT.json
bash $K/run_read_v.sh read
echo ZZFAMLEG_DONE
