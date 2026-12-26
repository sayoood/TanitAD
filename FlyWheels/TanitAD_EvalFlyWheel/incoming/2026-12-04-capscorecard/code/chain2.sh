#!/bin/bash
# waits for both label chains, then frame check + fan terms (sequential, one process)
cd /workspace/capsc
while [ ! -f out/chain_done_0.txt ] || [ ! -f out/chain_done_1.txt ]; do sleep 30; done
R=/workspace/r8ns
export PYTHONPATH=/workspace/navsim-thor/src/navsim-v11:/workspace/navsim-thor/src/nuplan-devkit OMP_NUM_THREADS=1
PY=/workspace/venvs/navsim-cpu/bin/python
TANITEVAL_ROOT=$R/code/tree/taniteval FAMEXT_DIR=/workspace/capsc/code nice -n 19 $PY code/frame_check.py --inputs $R/navtest/inputs/navtest_inputs.json.gz --cache-dir $R/navtest/nsexp/w3_navtest_v1/metric_cache_navtest --logs-root $R/navtest/nsdata/openscene/navsim_logs/test --every 400 --out out/frame_check.json > out/log_frame.txt 2>&1
F=$R/nt/x2x3/fanhead; B=$F/roll_fh12478/bridge
for s in 0 1; do
  if [ $s = 0 ]; then FAN=$B/fan_R8_LEGAL.npz; else FAN=$B/fan_R8_LEGAL_s1.npz; fi
  nice -n 19 $PY code/cap_fan.py --fan $FAN --scores $F/scores_s$s --inputs $R/navtrain/inputs/navtrain_sample_inputs.json.gz --bridge-py $R/code/tree/taniteval/taniteval/bench/navsim/bridge.py --out out/cap_fan_s$s.jsonl > out/log_fan_$s.txt 2>&1
done
echo CHAIN2_DONE > out/chain2_done.txt
