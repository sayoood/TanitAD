#!/bin/bash
R=/workspace/refe; P=$R/profile
export PYTHONPATH=$P/code REFE_BACKBONE_ROOT=$R/smoke/empty_bb PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PROF_MATMUL_TF32=1
[ -e /workspace/locks/PRIORITY_refcv9 ] && { echo PRIORITY; exit 75; }
flock -w 600 /workspace/locks/gpu.lock bash -c '[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || exit 76
/workspace/refe/venv/bin/python /workspace/refe/profile/code/l2_repro.py --index /workspace/refe/index_l3_pod.csv --ckpt /workspace/refe/ckpt/p5c/c1/model_final.pt --ckpt-sha256 f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4 --calib-table /workspace/refe/smoke/calib_table_564.json --calib table --trunk-precision fp32 --scorer-precision fp32 --tf32 on --n-tokens 300 --batch 4 --device cuda --out /workspace/refe/profile/ctrl_repro_fix.json > /workspace/refe/profile/log_repro_fix.txt 2>&1'
echo rc=$? > $P/DONE_repro_fix
