#!/bin/bash
# usage: run_dump3.sh <out-dir> <episodes> [extra args]   (v3: runs v3/code/dump_heads_r9.py, CPU, 4 threads)
export PATH="/c/Users/Admin/venvs/tanitad/Scripts:$PATH"
T=C:/Users/Admin/e3video_work/work/tree
export PYTHONPATH="$T/stack;$T/taniteval"
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=-1
OUT=$1; EPS=$2; shift 2
cd C:/Users/Admin/e3video_work/v3/code
exec /c/Users/Admin/venvs/tanitad/Scripts/python.exe -X utf8 dump_heads_r9.py --ckpt C:/Users/Admin/e3video_work/pull/model_ema.pt --config C:/Users/Admin/e3video_work/pull/config.json --out-dir "$OUT" --episodes "$EPS" --device cpu --banked-tree E3_R9_pf "$@"
