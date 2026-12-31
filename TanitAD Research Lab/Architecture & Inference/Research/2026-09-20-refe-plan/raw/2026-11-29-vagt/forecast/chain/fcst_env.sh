#!/bin/bash
# VAGT-FORECAST (HF) GPU chain: shared environment + helpers (sourced by run_fcst_chain.sh).  Build agent 2026-12-02, modelled on vagt/chain/vagt_env.sh (same memgate, same GPU-lock protocol).
# DRY=1: every check runs, every state-changing command is PRINTED not run; RUN defaults to forecast/chain/dry/run (never F:).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
DRY=${DRY:-0}
CH=E:/Projects/TanitAD-artifacts/vagt/forecast/chain
ART=E:/Projects/TanitAD-artifacts
FBUILD=$ART/vagt/forecast/build                                   # the landed-source reference for check (c)
FCARD_DIR=$ART/vagt/forecast
MIRROR=C:/Users/Admin/tanitad-push
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
if [ "$DRY" = 1 ]; then RUN=${FCST_RUN:-$CH/dry/run}; else RUN=${FCST_RUN:-F:/vagt_fcst_run}; fi
TIP=${DRY_TIP:-$RUN/tip}; [ "$DRY" = 1 ] || TIP=$RUN/tip          # DRY_TIP (DRY only): an existing export to rehearse on instead of exporting 1.3 GB again
PKG="$TIP/$PKR"
PYD=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe          # the gate's and the trainer's interpreter (as the VAGT / VDAC-TRK chains)
# the frozen cards (file sha256 = the .sha256 next to each)
CARD_SHA=12f583f7f1726a490e579a3171f5b55efb306274335bb7a1612d4125eb61aecc     # PREREG_VAGT_FORECAST.md
ERR1_SHA=f3b563ecfc4a870682cc9ceb042176dc1348084f25ca161b8ec885c383279a6f     # ERRATUM_1_FORECAST.md
ERR2_SHA=c6bf36170013a1d7d9fb27935eb019fc974e697ba8b0a5379985b47bd335993d     # ERRATUM_2_FORECAST.md
C1=F:/safehead_cache/ckpt/C1/model_final.pt
HC40_SRC=$ART/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt
POOL_SRC=$ART/vdactrk/POOL50_logs.txt
HC40_SHA=d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9
POOL_SHA=228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1
HFKEYS_SHA=91903bac9ab48c0c8095ae0e8f236f798bf035ad362b092daf3bc1395f80c1f9     # HF_POOL_KEYS.txt (15,571 keys; ERRATUM_1 sec 1)
FIDX=F:/vdactrk_meta/frame_index_564.json
SEQ_DONE=$ART/mm/seq/after_shuf_seq.DONE                          # the GPU dump sequencer's last line (mm/seq/after_shuf_seq.sh)
LOCK=C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock           # the VDAC-TRK / VAGT / ENS lock, same protocol (stage2_sft.take_lock)
MARK=C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active    # ENS chain-active mark: while it exists nobody else takes the lock
PYT_SIDE=C:/Users/Admin/pyt_drl                                   # pure-python pytest side folder (G-SUITE runs `sys.executable -m pytest`; driverl-eval has none)
ARMS=${FCST_ARMS:-"s0 s1 rep"}                                    # card sec 3 table order: HF-s0, HF-s1, HF-REP
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones
export TEMP="$RUN/tmp" TMP="$RUN/tmp" TMPDIR="$RUN/tmp"
mkdir -p "$RUN/tmp" "$RUN/logs" "$RUN/markers" "$RUN/inputs"

say() { echo "[$(date -u +%FT%TZ)] $*" >> "$RUN/CHAIN.log"; [ "$DRY" = 1 ] && echo "[$(date -u +%FT%TZ)] $*"; return 0; }
dry() { echo "DRY WOULD RUN: $*"; }          # print a state-changing command in DRY mode
prof_for() { case $1 in s0) echo refe_vagt_hf8;; s1) echo refe_vagt_hf8_s1;; rep) echo refe_vagt_hf8_rep;; esac; }
args_for() { $PYD -I "$CH/fcst_argv_tool.py" str "$1"; }          # the registered argv of an arm (chain/argv/<arm>.json), one line: what the gate binds AND what the trainer gets
workers_for() { $PYD -I "$CH/fcst_argv_tool.py" workers "$1"; }
# commit free (MB), from Win32_OperatingSystem.FreeVirtualMemory (as VDAC-TRK / VAGT)
fm() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB,0)" < /dev/null | tr -dc 0-9; }
# commit needed (MB) before a stage.  MINT (CPU gate smoke, 3 slots x 4 cams x batch 2): 8000 ESTIMATED.  TRAIN: the parent VAGT arm (3 workers) peaked near 15.4 GB commit (MM, MEASURED on the
# commit log: dev box free commit 14.5 GB at the s0 start fell to 1.0-7 GB during the run).  The forecast trainer feeds THREE history slots: a host batch is 8 x 3 x 4 cams x 3 x 512 x 960 x 4 B = 566 MB
# (parent 189 MB), prefetch 2 x workers batches in flight, each spawned worker ~1.75 GB.  ESTIMATED need = 9.7 GB + 2.9 GB per worker + 10 % -> workers 3: ~20.0 GB, 2: ~16.9, 1: ~13.8.
# Override with FCST_TRAIN_COMMIT_MB.  (workers is an argv lever pinned by vagt_gate.REGISTERED; the chain never changes it.)
need_mb() {   # $1 tag
  case "$1" in
    train_*) if [ -n "${FCST_TRAIN_COMMIT_MB:-}" ]; then echo "$FCST_TRAIN_COMMIT_MB"; else local w; w=$(workers_for "${1#train_}"); echo $(( (9700 + 2900 * ${w:-3}) * 11 / 10 )); fi;;
    mint_*)  echo "${FCST_MINT_COMMIT_MB:-8000}";;
    *)       echo 6000;;
  esac
}
memgate() {   # $1 tag: wait until commit free >= need MB on 3 consecutive checks (DRY: one reading, printed)
  local ok=0 f n=0 need; need=$(need_mb "$1")
  if [ "$DRY" = 1 ]; then f=$(fm); say "memgate $1: commit free ${f:-?} MB (need >= $need on 3 consecutive checks)"; return 0; fi
  while [ $ok -lt 3 ]; do
    f=$(fm); [ "${f:-0}" -ge "$need" ] && ok=$((ok+1)) || ok=0
    n=$((n+1)); [ $((n % 30)) -eq 1 ] && say "memgate $1: commit free ${f:-?} MB (need $need) ok $ok/3"
    [ $ok -lt 3 ] && sleep 20
  done
}
# GPU lock: stage2_sft.take_lock protocol, byte for byte the VAGT chain's (O_EXCL create unless the chain_active mark exists; release only if the content is ours)
ME="{\"job\": \"vagt-fcst-train\", \"pid\": $$, \"host\": \"$(hostname)\"}"
take_lock() { until [ ! -e "$MARK" ] && ( set -o noclobber; printf '%s' "$ME" > "$LOCK" ) 2> /dev/null; do say "waiting for the GPU lock ($(cat "$LOCK" 2>/dev/null | cut -c1-80))"; sleep 60; done; say "GPU lock taken ($1)"; }
release_lock() { [ "$(cat "$LOCK" 2>/dev/null)" = "$ME" ] && rm -f "$LOCK" && say "GPU lock released"; return 0; }
# the environment a VAGT python needs (vagt_paths.py: TANITAD_REFE_PKG = the refe dir, TANITAD_STACK = the dir holding the `tanitad` package)
fcst_env() { export TANITAD_REFE_PKG="$PKG/refe" TANITAD_STACK="$TIP/stack"; }
