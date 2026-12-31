#!/usr/bin/env bash
# CPU smoke of vagt_train.py: <= 20 updates on the 13 HC40 logs' REAL labels, tiny random trunk, SYNTHETIC frames (no readable real frame tree / C1 checkpoint here).
# usage: run_smoke.sh <fut_steps 0|8> <out_dir>
set -u
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
FUT=${1:-0}; OUT=${2:?}
V=E:/Projects/TanitAD-artifacts/vagt
FX=$V/tmp/fx
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
CKSHA=$(grep -o '"ckpt_sha256": "[0-9a-f]*"' $FX/fx.json | grep -o '[0-9a-f]\{64\}')
IXSHA=$(grep -o '"frame_index_sha256": "[0-9a-f]*"' $FX/fx.json | grep -o '[0-9a-f]\{64\}')
export VAGT_TEST_MODEL_CFG='{"width": 32, "depth": 2, "heads": 2, "img_h": 32, "img_w": 64, "n_cameras": 2, "cameras": ["CAM_F0", "CAM_L0"], "lora_rank": 4, "reg_heads": 2}'
WFUT=0.0; [ "$FUT" != "0" ] && WFUT=0.1
HC=E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt
PL=E:/Projects/TanitAD-artifacts/vdactrk/POOL50_logs.txt
$PY $V/build/vagt_train.py --vagt-ckpt $FX/tiny.pt --vagt-ckpt-sha256 $CKSHA --vagt-labels E:/Projects/TanitAD-artifacts/agentlab/label_store \
  --vagt-exclude-logs $HC --vagt-exclude-sha256 d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9 \
  --vagt-include-logs $PL --vagt-include-sha256 228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1 \
  --vagt-frames $V/tmp/none --vagt-frame-index $FX/frame_index.json --vagt-frame-index-sha256 $IXSHA --vagt-calib "" --vagt-out "$OUT" \
  --vagt-seed 0 --vagt-max-updates 10000 --vagt-batch 8 --vagt-accum 1 --vagt-epochs 2 --vagt-lr 0.0002 --vagt-warmup 5 \
  --vagt-ctx-dim 256 --vagt-width 256 --vagt-heads 8 --vagt-depth 2 --vagt-queries 64 --vagt-fut-steps $FUT --vagt-fut-source obs \
  --vagt-w-exist 1.0 --vagt-w-cls 1.0 --vagt-w-box 0.2 --vagt-w-yaw 1.0 --vagt-w-vel 0.1 --vagt-w-fut $WFUT \
  --vagt-workers 0 --vagt-smoke-steps 20 --vagt-smoke-batch 4 --vagt-smoke-pool hc40 --vagt-smoke-synth-frames
echo "rc=$?"
