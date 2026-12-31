#!/bin/bash
# VDAC-TRK chain: shared environment + helpers (sourced by mint_tokens.sh and run_vdt_chain.sh). MM build agent 2026-11-29.
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
LANDED=8f0f5b81940c30e020c3a70e3fb1be6efe92cec2          # the tip of refs/heads/agent/arch-inf-20260803 in the mirror when the tokens were minted
MIRROR=C:/Users/Admin/tanitad-push
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
RUN=F:/vdactrk_run
TIP=$RUN/tip; PKG="$TIP/$PKR"
PYD=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe        # C1's inference interpreter (MM decision, HANDOFF_BUILD.md)
CH=E:/Projects/TanitAD-artifacts/vdactrk/chain
C1=F:/safehead_cache/ckpt/C1/model_final.pt
C1SHA=f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4
FIDX=F:/vdactrk_meta/frame_index_564.json
FIDXSHA=eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674
HC40_SHA=d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9
POOL_SHA=228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1
LOCK=C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock
MARK=C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active
export REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export TEMP="$RUN/tmp" TMP="$RUN/tmp" TMPDIR="$RUN/tmp"
mkdir -p "$RUN/tmp" "$RUN/logs" "$RUN/markers"

say() { echo "[$(date -u +%FT%TZ)] $*" >> "$RUN/CHAIN.log"; }
# commit free (MB), from Win32_OperatingSystem.FreeVirtualMemory
fm() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB,0)" < /dev/null | tr -dc 0-9; }
memgate() {   # $1 tag: wait until commit free >= need MB on 3 consecutive checks; need = 6000, or VDT_TRAIN_COMMIT_MB (14000) for train_*
  # MM 2026-11-30: s1 died at 21:37:12Z (DataLoader worker exited) with ~1 GB commit free. A training arm holds ~12 GB (MEASURED: 14,159 MB free at
  # s1's start -> 1-2 GB during), so a 6000 MB gate let it start with ~2 GB of margin. 14000 = the free commit at s0/shuf/s1 starts (nothing else big running).
  local ok=0 f n=0 need=6000
  case "$1" in train_*) need=${VDT_TRAIN_COMMIT_MB:-14000};; esac
  while [ $ok -lt 3 ]; do
    f=$(fm); [ "${f:-0}" -ge $need ] && ok=$((ok+1)) || ok=0
    n=$((n+1)); [ $((n % 30)) -eq 1 ] && say "memgate $1: commit free ${f:-?} MB (need $need) ok $ok/3"
    [ $ok -lt 3 ] && sleep 20
  done
}
args_for() {  # $1 arm (s0|s1|shuf) -> the registered argv (refe/vdt_gate.py profiles), --out F:/vdactrk_run/train_<arm>
  local arm=$1 seed upd extra=""
  case $arm in s0) seed=0; upd=10000;; s1) seed=1; upd=10000;; shuf) seed=0; upd=2000; extra="--shuffle-seed 0";; esac
  echo "--ckpt $C1 --ckpt-sha256 $C1SHA --labels E:/Projects/TanitAD-artifacts/aux_drivable/label_store --exclude-logs $RUN/inputs/HC40.txt --exclude-sha256 $HC40_SHA --include-logs $RUN/inputs/POOL50_logs.txt --include-sha256 $POOL_SHA --navtest-store E:/Projects/TanitAD-artifacts/aux_drivable/label_store_navtest --frames F:/vdactrk_frames --frame-index $FIDX --frame-index-sha256 $FIDXSHA --calib F:/vdactrk_meta/calib_table_564.json --out $RUN/train_$arm --seed $seed --max-updates $upd --batch 8 --accum 1 --epochs 2 --lr 0.0002 --w-aux 0.1 --warmup 50 --aux-tap visual --aux-depth 2 --aux-feed off --backbone vitl16 --workers 3 $extra"
}
prof_for() { echo "refe_vdt_$1"; }
