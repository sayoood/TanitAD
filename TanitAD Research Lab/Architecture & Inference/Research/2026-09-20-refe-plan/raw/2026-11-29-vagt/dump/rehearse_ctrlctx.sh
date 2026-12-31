#!/bin/bash
# MM 2026-11-30: REHEARSAL of the VAGT dump's first real step (CTRL-CTX) BEFORE the chain reaches it, under the REAL interpreter ($PYD = driverl-eval),
# the real tip export, the real CTRL-CTX job/tokens and C1, on CPU (--device cpu --no-lock, CUDA_VISIBLE_DEVICES=-1: the GPU is VDAC-TRK's).
# Heads = the launch gate's 3-update SMOKE heads (F:/vagt_run/gate_<arm>/work/*/smoke), so --no-expect (their update count is 3, not the registered one);
# `expect` itself is still run on each smoke dir to exercise that step.  Lesson: memory devbox-driverl-eval-gate-traps (DRY ran another interpreter).
# Writes ONLY under $R.  Usage: bash rehearse_ctrlctx.sh
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
set -u
R=F:/vagt_run/tmp/rehearse_dump
mkdir -p "$R/tmp"
PYD=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
H=E:/Projects/TanitAD-artifacts/vagt/dump
TIP=F:/vagt_run/tip
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
export TANITAD_REFE_PKG="$TIP/$PKR/refe" TANITAD_STACK="$TIP/stack"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones
export TEMP="$R/tmp" TMP="$R/tmp" TMPDIR="$R/tmp" CUDA_VISIBLE_DEVICES=-1
C1=F:/safehead_cache/ckpt/C1/model_final.pt
C1SHA=f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4
HC40_LIST=E:/Projects/TanitAD-artifacts/vagt/card/HC40_VAGT_TOKENS.txt
HC40_LIST_SHA=c952d509cd2d1644c85dcbc8ceebb46bacd8eeb588cd2ee749c85229a0b97d50
echo "[$(date -u +%FT%TZ)] start"
HEADS=""
for a in s0 s1 shuf; do
  sd=$(ls -d F:/vagt_run/gate_$a/work/vagt_*/smoke | head -1)
  $PYD $H/vagt_dump.py expect --arm $a --train-dir "$sd" --out "$R/expect_$a.json" > "$R/expect_$a.log" 2>&1; echo "expect $a rc $?"
  HEADS="$HEADS --head $a=$sd/vagt_head.pt"
done
$PYD $H/vagt_dump.py ctrlctx-tokens --set hc40 --hc40-list $HC40_LIST --hc40-sha256 $HC40_LIST_SHA --out "$R/ctrlctx_tokens.txt" > "$R/ctrlctx_tokens.log" 2>&1
echo "ctrlctx-tokens rc $?"
cmp "$R/ctrlctx_tokens.txt" F:/vagt_run/inputs/CTRLCTX_TOKENS_EXPECTED.txt && echo "tokens == CTRLCTX_TOKENS_EXPECTED.txt" || echo "tokens DIFFER from CTRLCTX_TOKENS_EXPECTED.txt"
echo "[$(date -u +%FT%TZ)] ctrlctx start"
$PYD $H/vagt_dump.py ctrlctx --set hc40 --ctx-job F:/vagt_run/inputs/CTRLCTX_JOB.json --tokens "$R/ctrlctx_tokens.txt" $HEADS --no-expect \
  --ckpt $C1 --c1-sha256 $C1SHA --backbone vitl16 --frames F:/vdactrk_frames --frame-index F:/vdactrk_meta/frame_index_564.json \
  --frame-index-sha256 eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674 --calib F:/vdactrk_meta/calib_table_564.json \
  --device cpu --no-lock --out "$R/ctrlctx.json" > "$R/ctrlctx.log" 2>&1
echo "ctrlctx rc $?"
tail -3 "$R/ctrlctx.log" | cut -c1-400
echo "[$(date -u +%FT%TZ)] end"
