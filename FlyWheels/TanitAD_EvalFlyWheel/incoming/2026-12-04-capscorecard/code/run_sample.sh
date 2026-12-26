#!/bin/bash
SH=$1
export PYTHONPATH=/workspace/navsim-thor/src/navsim-v11:/workspace/navsim-thor/src/nuplan-devkit
export TANITEVAL_ROOT=/workspace/r8ns/code/tree/taniteval FAMEXT_DIR=/workspace/capsc/code OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=/workspace/r8ns; X=$R/nt/x2x3/fanhead/roll_fh12478/bridge
cd /workspace/capsc
nice -n 19 /workspace/venvs/navsim-cpu/bin/python code/cap_label.py --inputs $R/navtrain/inputs/navtrain_sample_inputs.json.gz \
  --cache-dir $R/navtrain/nsexp/r8sel_navtrain/metric_cache_navtrain_sample --maps-root $R/navtest/nsdata/maps \
  --logs-root $R/navtrain/navsim_logs/trainval --seam s0=$X/seam_R8_LEGAL.npz --seam s1=$X/seam_R8_LEGAL_s1.npz \
  --out /workspace/capsc/out --tag sample --shard $SH --limit 0
