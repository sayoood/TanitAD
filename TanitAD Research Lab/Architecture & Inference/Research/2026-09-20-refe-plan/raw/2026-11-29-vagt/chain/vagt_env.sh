#!/bin/bash
# VAGT-TRK chain: shared environment + helpers (sourced by run_vagt_chain.sh). Modelled on vdactrk/chain/vdt_env.sh (MM build agent 2026-11-29).
# DRY=1: every check runs, every state-changing command is PRINTED not run; RUN defaults to chain/dry/run (never F:).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
DRY=${DRY:-0}
CH=E:/Projects/TanitAD-artifacts/vagt/chain
ART=E:/Projects/TanitAD-artifacts
BUILD=$ART/vagt/build
MIRROR=C:/Users/Admin/tanitad-push
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
if [ "$DRY" = 1 ]; then RUN=${VAGT_RUN:-$CH/dry/run}; else RUN=${VAGT_RUN:-F:/vagt_run}; fi
TIP=$RUN/tip; PKG="$TIP/$PKR"
PYD=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe        # C1's inference interpreter: gate, trainer (as VDAC-TRK)
CARD=$ART/vagt/card/PREREG_VAGT_TRK.md
CARD_SHA=3379186499a17de2f9ee1688ae93ab2f779d88f5ca09866940adbb2e3e001145   # = card/PREREG_VAGT_TRK.sha256, frozen
VDAC_MARK=F:/vdactrk_run/markers                                  # READ ONLY
C1=F:/safehead_cache/ckpt/C1/model_final.pt                       # read by the trainer only
FIDX=F:/vdactrk_meta/frame_index_564.json
LABELS=$ART/agentlab/label_store
HC40_SRC=$ART/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt
POOL_SRC=$ART/vdactrk/POOL50_logs.txt
HC40_SHA=d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9
POOL_SHA=228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1
LOCK=C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock           # the VDAC-TRK / ENS lock, same protocol (stage2_sft.take_lock)
MARK=C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active    # ENS chain-active mark: while it exists nobody else takes the lock
ARMS="s0 s1 shuf"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones
export TEMP="$RUN/tmp" TMP="$RUN/tmp" TMPDIR="$RUN/tmp"
mkdir -p "$RUN/tmp" "$RUN/logs" "$RUN/markers" "$RUN/inputs"

say() { echo "[$(date -u +%FT%TZ)] $*" >> "$RUN/CHAIN.log"; [ "$DRY" = 1 ] && echo "[$(date -u +%FT%TZ)] $*"; return 0; }
dry() { echo "DRY WOULD RUN: $*"; }          # print a state-changing command in DRY mode
prof_for() { case $1 in s0) echo refe_vagt_f8;; s1) echo refe_vagt_f8_s1;; shuf) echo refe_vagt_f8_shuf;; esac; }
args_for() { $PYD -I "$CH/argv_tool.py" str "$1"; }   # the registered argv of an arm (chain/argv/<arm>.json), one line
# commit free (MB), from Win32_OperatingSystem.FreeVirtualMemory (as VDAC-TRK)
fm() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB,0)" < /dev/null | tr -dc 0-9; }
memgate() {   # $1 tag: wait until commit free >= need MB on 3 consecutive checks; need = 6000, or VAGT_TRAIN_COMMIT_MB (14000) for train_* (DRY: one reading, printed)
  # MM 2026-11-30: VDAC-TRK s1 (same frozen C1 trunk, same batch) died at 21:37:12Z of commit exhaustion after a 6000 MB gate admitted a ~12 GB arm
  # (`ART/vdactrk/chain/CRASH_S1_20261130.md`). Takes effect at the next chain start: a running chain sourced this file once, at its start.
  local ok=0 f n=0 need=6000
  case "$1" in train_*) need=${VAGT_TRAIN_COMMIT_MB:-14000};; esac
  if [ "$DRY" = 1 ]; then f=$(fm); say "memgate $1: commit free ${f:-?} MB (need >= $need on 3 consecutive checks)"; return 0; fi
  while [ $ok -lt 3 ]; do
    f=$(fm); [ "${f:-0}" -ge $need ] && ok=$((ok+1)) || ok=0
    n=$((n+1)); [ $((n % 30)) -eq 1 ] && say "memgate $1: commit free ${f:-?} MB (need $need) ok $ok/3"
    [ $ok -lt 3 ] && sleep 20
  done
}
# GPU lock: stage2_sft.take_lock protocol, byte for byte the VDAC-TRK chain's (O_EXCL create unless the chain_active mark exists; release only if the content is ours)
ME="{\"job\": \"vagt-train\", \"pid\": $$, \"host\": \"$(hostname)\"}"
take_lock() { until [ ! -e "$MARK" ] && ( set -o noclobber; printf '%s' "$ME" > "$LOCK" ) 2> /dev/null; do say "waiting for the GPU lock ($(cat "$LOCK" 2>/dev/null | cut -c1-80))"; sleep 60; done; say "GPU lock taken ($1)"; }
release_lock() { [ "$(cat "$LOCK" 2>/dev/null)" = "$ME" ] && rm -f "$LOCK" && say "GPU lock released"; return 0; }
# the environment a VAGT python needs (vagt_paths.py: TANITAD_REFE_PKG = the refe dir, TANITAD_STACK = the dir holding the `tanitad` package)
vagt_env() { export TANITAD_REFE_PKG="$PKG/refe" TANITAD_STACK="$TIP/stack"; }
