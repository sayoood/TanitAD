#!/bin/bash
# usage: run_prof.sh <tag> <codedir> [extra env...]  ; GPU under protocol
TAG=$1; CODEDIR=$2; shift 2
R=/workspace/refe; SM=$R/smoke; P=$R/profile; OUT=$P/out_$TAG
rm -rf "${OUT:?}"
export PYTHONPATH=$CODEDIR REFE_BACKBONE_ROOT=$SM/empty_bb PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PROF_CODE=$CODEDIR PROF_OUT=$P/prof_$TAG.json "$@"
[ -e /workspace/locks/PRIORITY_refcv9 ] && { echo PRIORITY; exit 75; }
flock -w 600 /workspace/locks/gpu.lock bash -c '[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || exit 76;
 nvidia-smi dmon -s um -d 2 > '$P'/dmon_'$TAG'.txt 2>&1 &
 DP=$!
 '$R'/venv/bin/python '$P'/prof_driver.py --index '$SM'/index_smoke8.csv --ckpt '$R'/ckpt/p5c/c1/model_final.pt --ckpt-sha256 f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4 --calib-table '$SM'/calib_table_564.json --calib table --out '$OUT' --seed 0 --arms s0,red --steps 2000 --lr 5e-05 --lora-lr 5e-05 --warmup 50 --weight-decay 0.01 --lora-weight-decay 0.0 --train-scene-proj 0 --batch 8 --micro-batch 1 --grad-ckpt '${GC:-0}' --gamma 2.0 --save-steps 0,250,500,1000,2000 --red-seed 20261127 --trunk-precision fp32 --scorer-precision fp32 --tf32 on --io-threads 6 --device cuda --state-every 40 --unit-steps 80 --smoke-steps '${NSTEPS:-3}' > '$P'/log_'$TAG'.txt 2>&1; rc=$?; kill $DP; exit $rc'
echo rc=$? > $P/DONE_$TAG
