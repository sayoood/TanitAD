#!/bin/bash
# usage: run_label.sh TAG LIMIT SHARD
TAG=$1; LIM=$2; SH=$3
export PYTHONPATH=/workspace/navsim-thor/src/navsim-v11:/workspace/navsim-thor/src/nuplan-devkit
export TANITEVAL_ROOT=/workspace/r8ns/code/tree/taniteval FAMEXT_DIR=/workspace/capsc/code OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=/workspace/r8ns; X=$R/nt/x2x3/navtest/a1/bridge_navtest
cd /workspace/capsc
nice -n 19 /workspace/venvs/navsim-cpu/bin/python code/cap_label.py --inputs $R/navtest/inputs/navtest_inputs.json.gz \
  --cache-dir $R/navtest/nsexp/w3_navtest_v1/metric_cache_navtest --maps-root $R/navtest/nsdata/maps \
  --logs-root $R/navtest/nsdata/openscene/navsim_logs/test --seam s0=$X/seam_R8_LEGAL.npz --seam s1=$X/seam_R8_LEGAL_s1.npz \
  --out /workspace/capsc/out --tag $TAG --shard $SH --limit $LIM
