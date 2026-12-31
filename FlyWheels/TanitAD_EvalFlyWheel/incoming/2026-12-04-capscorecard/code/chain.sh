#!/bin/bash
# chain.sh I  : navtest shard I/2, then sample shard I/2
cd /workspace/capsc
bash run_label.sh navtest 0 $1/2 > out/log_navtest_$1.txt 2>&1
bash run_sample.sh $1/2 > out/log_sample_$1.txt 2>&1
echo CHAIN_DONE > out/chain_done_$1.txt
