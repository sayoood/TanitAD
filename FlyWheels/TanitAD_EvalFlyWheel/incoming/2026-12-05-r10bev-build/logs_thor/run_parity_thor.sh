#!/bin/bash
# usage: run_parity_thor.sh <tag> <extra PYTHONPATH prefix or "-"> <logs-dir> <maps-root> <n> ; CPU only, one process
W=/home/nvidia/r8ns/nt/r10bev_test
tag="$1"; pp="$2"; logs="$3"; maps="$4"; n="$5"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
P="$W/tree_ov/stack:$W/tree_ov/stack/scripts"
[ "$pp" != "-" ] && P="$pp:$P"
export PYTHONPATH="$P"
mkdir -p $W/logs/parity
cd $W
nice -n 19 /home/nvidia/venvs/navsim-cpu/bin/python $W/bevsem_devkit_parity.py --logs-dir "$logs" --maps-root "$maps" --n "$n" --out $W/logs/parity/parity_$tag.json > $W/logs/parity/parity_$tag.out 2>&1
echo "parity_$tag rc=$?" | tee -a $W/logs/parity/SUMMARY.txt
