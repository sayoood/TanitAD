#!/bin/bash
# LEVEL 2 chains: shared environment + helpers (sourced by l2_pre.sh and l2_train_chain.sh).  Build agent 2026-12-02, modelled on vagt/forecast/chain/fcst_env.sh (same memgate, same GPU-lock protocol).
# DRY=1: every check runs, every state-changing command is PRINTED not run; RUN defaults to level2/chain/dry/run (never F:).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
DRY=${DRY:-0}
CH=E:/Projects/TanitAD-artifacts/level2/chain
ART=E:/Projects/TanitAD-artifacts
L2DIR=$ART/level2
BUILD=$L2DIR/build                                                # the staged build: l2_gate.py + the six scripts must equal the landed blobs (check c)
MIRROR=C:/Users/Admin/tanitad-push                                # read-only: git show / archive / rev-parse only
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
if [ "$DRY" = 1 ]; then RUN=${L2_RUN:-$CH/dry/run}; else RUN=${L2_RUN:-F:/l2_run}; fi
TIP=${DRY_TIP:-$RUN/tip}; [ "$DRY" = 1 ] || TIP=$RUN/tip          # DRY_TIP (DRY only): an existing export to rehearse on instead of exporting again
PKG="$TIP/$PKR"
PYD=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe          # torch 2.7.1+cu128 + cv2 4.11.0 (MEASURED 2026-12-02, import only, CUDA_VISIBLE_DEVICES=-1); the tanitad venv has NO cv2
PYT_SIDE=C:/Users/Admin/pyt_drl                                   # pure-python pytest side folder (G-SUITE runs `sys.executable -m pytest`; driverl-eval has none)
# the sealed inputs (Amendment 1 sec 1; MM_COMMANDS.txt)
IDX=$BUILD/index_l2/index_l2.csv
IDX_SHA=55b07a8ec41e91f3d51a38b86660f65f96c053867887259ff6ee6106ce1a326e
IDX_N=7760
C1=${L2_C1:-F:/safehead_cache/ckpt/C1/model_final.pt}             # MM_COMMANDS names E:/.../trkscore/arms/C1/model_final.pt: that file DOES NOT EXIST (only its sha txt); this F: copy has the pinned sha (MEASURED 2026-12-02)
C1_SHA=f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4
CALIB=F:/vdactrk_meta/calib_table_564.json
SEQ_DONE=$ART/mm/seq/after_shuf_seq.DONE                          # the GPU dump sequencer's last line
FCST_DONE=F:/vagt_fcst_run/markers/CHAIN.DONE                     # the forecast-head chain (PI ordering: Level 2 after the forecast heads)
FCST_FAILED=F:/vagt_fcst_run/markers/CHAIN.FAILED
LOCK=C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock           # same protocol as stage2_sft.take_lock
MARK=C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones
export TEMP="$RUN/tmp" TMP="$RUN/tmp" TMPDIR="$RUN/tmp"
mkdir -p "$RUN/tmp" "$RUN/logs" "$RUN/markers" "$RUN/inputs" "$RUN/controls"

say() { echo "[$(date -u +%FT%TZ)] $*" >> "$RUN/CHAIN.log"; [ "$DRY" = 1 ] && echo "[$(date -u +%FT%TZ)] $*"; return 0; }
dry() { echo "DRY WOULD RUN: $*"; }
# commit free (MB), from Win32_OperatingSystem.FreeVirtualMemory (as VDAC-TRK / VAGT / forecast)
fm() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB,0)" < /dev/null | tr -dc 0-9; }
# ---- commit needed (MB) before a GPU stage.  BASIS (MEASURED, mm/commitlog/commit_20261130T2146.tsv, per-process private MB, max over the file):
#   vagt_train.py (C1 ViT-L trunk on cuda, batch 8, 4 cams x 512x960, bf16 autocast)   9,628 MB main process
#   vdt_train.py  (the same visual_ctx path)                                             9,291 MB main process
# The L2 repro / pass / train / OOF processes load the SAME C1 trunk on cuda (l2_common.load_c1 = vdt_train.load_trunk's recipe) and feed the SAME 4-camera input.  io is a THREAD pool (--io-threads),
# no worker processes, so the VAGT per-worker 2.9 GB term does not apply.  PRE_EST (repro batch 4, pass 16 tokens: no optimiser, no scorer copies) is taken as the VAGT main-process peak 9,700 MB
# (an upper bound).  TRAIN_EST adds 1,000 MB for 6 scorer models per arm (Adam state) + the 7,760-token pool arrays, ESTIMATED.  Each x 1.1 as in the other chains.
# L2_PRE_RESERVE_MB (default 0) is EXTRA headroom added to the repro/pass gate so a ~5.5-6 GB CPU harness job (VDAC DET, per-log memgate 6 GB) can still START beside it: set 6000 to give the
# harness priority (the controls then run only when the box is quiet), 0 to run beside a running harness job (it will WAIT at its own memgate for the duration of the control, never crash).
PRE_EST_MB=${L2_PRE_EST_MB:-9700}
TRAIN_EST_MB=${L2_TRAIN_EST_MB:-10700}
need_mb() {   # $1 tag
  case "$1" in
    pre_*)   echo $(( PRE_EST_MB * 11 / 10 + ${L2_PRE_RESERVE_MB:-0} ));;
    train_*|oof) echo $(( TRAIN_EST_MB * 11 / 10 ));;
    mint_*)  echo "${L2_MINT_COMMIT_MB:-8800}";;          # CPU gate smoke: C1 fp32 on CPU (1.3 GB + 1.3 GB load transient) + 32-image ViT-L fp32 activations (~3-4 GB) + python/torch ~1 GB: 8,000 ESTIMATED x 1.1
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
# GPU lock: stage2_sft.take_lock protocol, byte for byte the VAGT / forecast chains' (O_EXCL create unless the chain_active mark exists; release only if the content is ours)
JOB=${L2_JOB:-l2}
ME="{\"job\": \"$JOB\", \"pid\": $$, \"host\": \"$(hostname)\"}"
take_lock() { until [ ! -e "$MARK" ] && ( set -o noclobber; printf '%s' "$ME" > "$LOCK" ) 2> /dev/null; do say "waiting for the GPU lock ($(cat "$LOCK" 2>/dev/null | cut -c1-80))"; sleep 60; done; say "GPU lock taken ($1)"; }
release_lock() { [ "$(cat "$LOCK" 2>/dev/null)" = "$ME" ] && rm -f "$LOCK" && say "GPU lock released"; return 0; }

# tip export (shared by l2_pre and l2_train_chain; whichever needs it first makes it).  Needs inputs/TIP_COMMIT (40-hex first line), written by the MM.  mkdir is the atomic lock.
# result: $RUN/tip + $RUN/tip.commit + $RUN/markers/TIP_EXPORT.DONE; sets L2_COMMIT.  The export is this chain's own scratch (HANDOFF lists its deletion).
export_tip() {
  local TC=$RUN/inputs/TIP_COMMIT COMMIT
  if [ ! -f $TC ]; then
    if [ "$DRY" = 1 ]; then say "DRY: $TC absent -> the real chain would poll every 60 s (the MM writes it)"; return 3; fi
    say "waiting for $TC"; until [ -f $TC ]; do sleep 60; done; sleep 5
  fi
  COMMIT=$(grep -m1 -oE '^[0-9a-f]{40}' $TC) || true
  [ -n "$COMMIT" ] || { say "TIP_COMMIT has no 40-hex commit on its first line"; return 1; }
  [ "$(git -C $MIRROR cat-file -t $COMMIT 2>/dev/null)" = commit ] || { say "commit $COMMIT is not a commit object in the mirror $MIRROR"; return 1; }
  L2_COMMIT=$COMMIT
  if [ "$DRY" = 1 ]; then
    if [ -n "${DRY_TIP:-}" ]; then say "DRY: rehearsing on the existing export $TIP (no export)"; else dry "git -C $MIRROR -c core.autocrlf=false archive $COMMIT <refe splits code eval stack/tanitad> | tar -x -C $TIP"; fi
    return 0
  fi
  if [ -f $RUN/markers/TIP_EXPORT.DONE ]; then
    [ "$(cat $RUN/tip.commit)" = "$COMMIT" ] || { say "export in $TIP is of $(cat $RUN/tip.commit), TIP_COMMIT says $COMMIT: move $TIP aside (it is this chain's own scratch) and delete markers/TIP_EXPORT.DONE"; return 1; }
    return 0
  fi
  until mkdir "$RUN/tip.lock" 2> /dev/null; do say "another l2 chain is exporting the tip"; sleep 30; [ -f $RUN/markers/TIP_EXPORT.DONE ] && return 0; done
  memgate export
  [ -e "$TIP" ] && rm -rf "${TIP:?}"       # a partial export of this chain's own earlier attempt (no TIP_EXPORT.DONE): its own scratch
  mkdir -p "$TIP"
  git -C $MIRROR -c core.autocrlf=false archive $COMMIT "$PKR/refe" "$PKR/splits" "$PKR/code" "$PKR/eval" "stack/tanitad" | tar -x -C "$TIP" || { rmdir "$RUN/tip.lock"; say "export of $COMMIT failed"; return 1; }
  echo $COMMIT > $RUN/tip.commit; date -u +%FT%TZ > $RUN/markers/TIP_EXPORT.DONE; rmdir "$RUN/tip.lock"
  say "tip exported: $COMMIT -> $TIP"
}
# the common START checks (a)-(d) on the exported tip.  Sets FAILS.
#  (a) the card + amendment sha256 vs their .sha256 files   (b) the four l2 profiles registered AND mintable in the exported launch_gate   (c) l2_gate.py + the six scripts of the export are byte-identical to level2/build
#  (d) data paths + sealed index sha256 + C1 sha256 + every frame / cache file the index names
start_checks() {
  FAILS=""
  local pair nm want got
  for pair in "PREREG_LEVEL2:$(head -1 $L2DIR/PREREG_LEVEL2.sha256 | cut -d' ' -f1)" "AMENDMENT_1_LEVEL2:$(head -1 $L2DIR/AMENDMENT_1_LEVEL2.sha256 | cut -d' ' -f1)"; do
    nm=${pair%%:*}; want=${pair##*:}
    got=$(sha256sum "$L2DIR/$nm.md" | cut -d' ' -f1)
    if [ "$got" = "$want" ]; then say "check (a) PASS: $nm sha256 ${got:0:16}"; else FAILS="$FAILS (a) $nm sha256 $got != its .sha256 $want;"; fi
  done
  local rb
  rb=$(cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD -I $CH/l2_argv_tool.py profiles "$PKG/refe" 2>&1 | grep -a ZZL2_B_ | tail -1)
  case "$rb" in ZZL2_B_OK*) say "check (b) PASS: ${rb:0:240}";; *) FAILS="$FAILS (b) ${rb:-launch_gate import produced no verdict};";; esac
  local f src
  for f in l2_gate.py build_index_l2.py l2_common.py l2_controls.py l2_cv.py l2_repro.py l2_train.py; do
    src=$BUILD/$f; [ $f = l2_gate.py ] && src=$BUILD/gate_stage/l2_gate.py
    cmp -s "$src" "$PKG/refe/$f" || FAILS="$FAILS (c) $f in the export differs from $src;"
  done
  [[ "$FAILS" == *"(c)"* ]] || say "check (c) PASS: l2_gate.py + 6 scripts byte-identical to level2/build"
  chk() { [ -e "$1" ] || FAILS="$FAILS (d) missing $2: $1;"; }
  chk "$IDX" "sealed index"; chk "$C1" "C1 checkpoint"; chk "$CALIB" "calib table"; chk "$REFE_BACKBONE_ROOT" "backbone root"; chk "$PYT_SIDE/pytest/__init__.py" "pytest side folder (G-SUITE)"
  chk "$PKG/refe/test_l2_train.py" "landed L2 suite scripts"; chk "$PKG/eval" "eval dir (p5c_read)"
  local isha csha
  isha=$(sha256sum "$IDX" 2>/dev/null | cut -d' ' -f1); [ "$isha" = "$IDX_SHA" ] || FAILS="$FAILS (d) index sha256 $isha != $IDX_SHA;"
  [ "$(( $(wc -l < "$IDX") - 1 ))" = "$IDX_N" ] || FAILS="$FAILS (d) index rows != $IDX_N;"
  csha=$(sha256sum "$C1" 2>/dev/null | cut -d' ' -f1); [ "$csha" = "$C1_SHA" ] || FAILS="$FAILS (d) C1 sha256 $csha != $C1_SHA;"
  local fr
  fr=$($PYD -I $CH/l2_argv_tool.py paths "$IDX" 2>&1 | tail -1)
  case "$fr" in ZZL2_PATHS_OK*) say "check (d) PASS: ${fr:0:160}";; *) FAILS="$FAILS (d) index paths: ${fr:0:200};";; esac
}
