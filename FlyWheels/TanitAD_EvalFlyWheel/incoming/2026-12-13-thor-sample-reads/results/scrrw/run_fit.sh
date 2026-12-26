#!/bin/bash
# MM 4a3d05 2026-12-15: SCR-REWEIGHT stage A fit-eval on the REAL Thor dump (R10-SCR EMA 21,837, 2,089 navtrain tokens x 2 seeds), per RUNBOOK_SCR.md sec. 4
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; R=C:/Users/Admin/r10scr_gate/scrrw_real; K=$R/kit/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-scr-reweight; B=$R/dump/roll_sr21837/bridge
mkdir -p $R/out
$PY -I C:/Users/Admin/r10scr_gate/capped2.py 2 $R/peak.json $PY -I $K/code/scr_core.py fit-eval --sample-inputs F:/TanitAD-scratch/bevtrial/navtrain_sample_inputs.json.gz \
  --fan-s0 $B/fan_R8_LEGAL.npz --fan-s1 $B/fan_R8_LEGAL_s1.npz --scores-s0 $R/dump/scores_s0 --scores-s1 $R/dump/scores_s1 \
  --seam-s0 $B/seam_R8_LEGAL.npz --seam-s1 $B/seam_R8_LEGAL_s1.npz --bridge-py $K/tests/_ref/taniteval/bench/navsim/bridge.py \
  --navsim-ci $K/tests/_ref/taniteval/adapters/navsim_ci.py --nt-heldout $R/kit/stack/tanitad/configs/refcv8_nt/nt_heldout.json \
  --nt-heldout-sha256 4b5b1aee2be780026c3df58ffc7924f8220459e4d9aa603ef801d76d8af95652 --out-dir $R/out --mlp > $R/fit.log 2>&1
echo "ZZFITRUN-RC $?" >> $R/fit.log
