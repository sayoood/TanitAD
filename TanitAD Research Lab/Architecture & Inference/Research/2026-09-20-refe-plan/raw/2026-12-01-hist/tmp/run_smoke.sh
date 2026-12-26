#!/bin/bash
# usage: run_smoke.sh <outdir> <limit> [RED]
export PYTHONPATH=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 PYTHONUNBUFFERED=1
[ -n "$3" ] && export HIST_RED=$3
C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 4000 1800 -- C:/Users/Admin/navsim-crun/venv/Scripts/python.exe E:/Projects/TanitAD-artifacts/ttcveto/hist/ttc_dump_hist.py --shard 0/3 --limit $2 --out $1
