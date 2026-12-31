#!/usr/bin/env bash
# r9_pr_v1_thor.sh -- THOR-SIDE runner of rung V1 of the SEALED PREREG_R9_PROGRESS_RESIDUAL: the forward-only roll of E3-final over the train300 clips and eval139.  NEW (V1 kit, 2026-12-05).
# NOTHING HERE HAS RUN ON A GPU.  Every path below was probed read-only over ssh on 2026-12-05 while Thor was training; see V1_RUNBOOK.md.  The train300 roll is an UNVERIFIED integration
# (camblind_roll_r9.py --camera identity through refcv8's train-remap mechanism): run phase `smoke` FIRST.
#
#   usage:  [V1_DRY=1] bash r9_pr_v1_thor.sh <phase> [--dry]        (after: source r9e3_read_env.thor.sh <read-tree commit>)
#   phases (each idempotent, each refuses when its inputs are absent):
#     preflight   read-only: every path exists, E3 done-marker, no trainer / GPU app, free disk, free memory.  Writes nothing.
#     inputs      CPU: train300 ids (sha256 order of the train4572 id list), windows json, train remap, E3 config copy with the train v9 md5.  RAW ids stay under $V1_OUT/private/
#     smoke       GPU, ONE lock hold: --smoke-stop-after 12 windows of train300 (identity camera).  Checks the roll runs, reads TRAIN clips and writes a bank.  < 5 min.
#     roll        GPU, ONE lock hold: eval139 identity roll seed 0 (the z_tac bank + the seed-0 dump, ~26 min) then the train300 identity roll (~55 min ESTIMATED), os-only
#     all         preflight, inputs, smoke, roll
# ENV PINS (REQUIRED, exit 4 when unset; same names / values as r9e3_read_env.thor.sh): R9E3_TREE R9E3_COMMIT R9E3_R9_RUN R9E3_OUT R9E3_PF_CODE PF_R8_CODE R9E3_REMAP R9E3_SPLIT R8_EVAL_KIT
#   V1_OUT = the output dir (default $R9E3_OUT/V1; Thor root had 30 GB free on 2026-12-05).  R8_NO_POSE_SYNC must be UNSET (the corrected clock, as E3's read).
# OPTIONAL: V1_KIT (dir holding r9_pr_v1.py, r9_pr_v1_train_inputs.py; default = the read tree's r9e3_read)  V1_PY (default /home/nvidia/venvs/tanitad-train/bin/python)  V1_LOCKF  V1_LOCK_MAX_S  V1_MIN_FREE_GB (default 12)  V1_MIN_AVAIL_GB (default 30)  V1_ZCHECK=1 (also roll eval seed 1: L-5)
# EXIT: 0 ok | 3 a step failed | 4 refused to start | 5 inputs missing | 6 trainer alive / GPU busy / disk / memory.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE="${1:-}"; shift || true
DRY="${V1_DRY:-0}"
for a in "$@"; do case "$a" in --dry) DRY=1;; *) echo "[v1] unknown argument '$a'" >&2; exit 4;; esac; done
case "$PHASE" in preflight|inputs|smoke|roll|all) ;; *) echo "[v1] usage: r9_pr_v1_thor.sh preflight|inputs|smoke|roll|all [--dry]" >&2; exit 4;; esac
PINS="R9E3_TREE R9E3_COMMIT R9E3_R9_RUN R9E3_OUT R9E3_PF_CODE PF_R8_CODE R9E3_REMAP R9E3_SPLIT R8_EVAL_KIT"
MISS=""; for _p in $PINS; do [ -n "${!_p:-}" ] || MISS="$MISS $_p"; done
[ -z "$MISS" ] || { echo "[v1] refusing: unset env pin(s):$MISS" >&2; exit 4; }
[ -z "${R8_NO_POSE_SYNC:-}" ] || { echo "[v1] refusing: R8_NO_POSE_SYNC is set (E3 reads the CORRECTED pose clock)" >&2; exit 4; }
T="$R9E3_TREE"; RUN9="$R9E3_R9_RUN"; CK="$RUN9/model_ema.pt"; CFG="$RUN9/config.json"
OUT="${V1_OUT:-$R9E3_OUT/V1}"; PRIV="$OUT/private"; LOGS="$OUT/logs"
PY="${V1_PY:-/home/nvidia/venvs/tanitad-train/bin/python}"
LOCKF="${V1_LOCKF:-/home/nvidia/refcv7_post/thor_gpu.lock}"; LOCK_MAX_S="${V1_LOCK_MAX_S:-43200}"
MIN_FREE_GB="${V1_MIN_FREE_GB:-12}"; MIN_AVAIL_GB="${V1_MIN_AVAIL_GB:-30}"
OPS="$T/stack/ops/r9e3_read"; KIT="${V1_KIT:-$OPS}"; R2OPS="$T/stack/ops/r9e2_read"
CB_SCRIPT="${R9E3_CAMBLIND_SCRIPT:-$T/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-11-03-refcv9-camblind/code/camblind_roll_r9.py}"
CB_REMAP_REL="C:/Users/Admin/refcv8_pf/refcv9_l1/code/refcv8_eval_remap_devbox_l1.json"     # camblind_roll_r9.py hard-codes this RELATIVE path: cwd = a dir holding it
TRAIN_CACHE=/home/nvidia/data/refcv8-b1-416x1024-train-4572
EVAL_IDS=/home/nvidia/data/eval139_ids.txt
EVAL_WINDOWS_S0="$R9E3_OUT/E3_R9_pf/windows_s0.json"
q() { printf '%q ' "$@"; }
X() { if [ "$DRY" = 1 ]; then echo "[dry] $(q "$@")"; return 0; fi; "$@"; }
ev() { echo "ZZV1-$1ZZ $(date -u +%H:%M:%SZ) ${*:2}"; [ "$DRY" = 1 ] || { mkdir -p "$OUT"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$OUT/V1_STATUS.txt"; }; }
renv() { local pp="$1"; shift
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u REFCV7_KIT -u REFCV7_REMAP_OVERRIDES -u REFCV7_REPO -u REFCV6_KIT -u REFCV6_REMAP_OVERRIDES -u REFCV6_REPO -u R8_NO_POSE_SYNC \
  PYTHONPATH="$pp" PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH=/nonexistent/hf_token \
  R8_LAUNCH_TREE="$T" R9E2_REMAP="${REMAP_FOR_ROLL:-$R9E3_REMAP}" R9E2_SPLIT="$R9E3_SPLIT" R9E2_PF_CODE="$R9E3_PF_CODE" L1_PF_CODE="$R9E3_PF_CODE" L1_R8_CODE="$PF_R8_CODE" "$@"; }
PYPATH="$T/stack:$T/stack/scripts:$T/taniteval"

# ------------------------------------------------------------------------------------------------------------------------------- preflight
preflight() {
  local bad=0 p
  chk() { if [ -e "$1" ]; then echo "[v1] PRESENT $1"; else echo "[v1] MISSING $1 ($2)"; bad=1; fi; }
  for p in "$CK" "$CFG" "$TRAIN_CACHE" /data/x; do :; done
  chk "$CK" "E3 final EMA weights"; chk "$CFG" "E3 config"; chk "$RUN9/summary.json" "E3 done-marker"
  chk "$TRAIN_CACHE" "train cache (4572 symlinks into physicalai-b1-w120-416x1024cyl: the frames are ALREADY on Thor, nothing is uploaded)"
  chk /home/nvidia/data/physicalai-b1-w120-416x1024cyl "the 366 GB frame store"
  chk /home/nvidia/data/v8labels/labels/s2_labels_v8_train.jsonl.gz "train labels"
  chk /home/nvidia/data/refcv6_speed_max_v8_train.jsonl "train speed-max sidecar"
  chk /home/nvidia/refcv8_v9labels/release_train4572/v9_labels_train.npz "train v9 labels (md5 83e30bd3791f0767707eade5f4671759)"
  chk "$EVAL_WINDOWS_S0" "E3 read's eval139 windows"; chk "$R9E3_OUT/E3_R9_pf/dump_s0" "E3 raw S2 dump seed 0"; chk "$R9E3_OUT/E3_R9_pf/dump_s1" "E3 raw S2 dump seed 1"
  chk "$CB_SCRIPT" "camblind_roll_r9.py"; chk "$R2OPS/camblind_roll_r9_e2.py" "its E2 launcher"; chk "$KIT/r9_pr_v1_launch.py" "this kit's train launcher"; chk "$KIT/r9_pr_v1_train_inputs.py" "this kit (set V1_KIT to the dir holding r9_pr_v1*.py; the read tree is frozen)"
  chk "$R9E3_REMAP" "E3 read's remap"; chk "$LOCKF" "the Thor GPU lock file"; chk "$PY" "python"
  grep -Eq '"done": *true' "$RUN9/summary.json" 2>/dev/null && grep -Eq '"final_step": *73280([^0-9]|$)' "$RUN9/summary.json" 2>/dev/null || { echo "[v1] E3 is NOT done (summary.json)"; bad=1; }
  if [ -s "$RUN9/train.pid" ] && kill -0 "$(cat "$RUN9/train.pid" 2>/dev/null)" 2>/dev/null; then echo "[v1] a trainer of E3's dir is alive"; bad=6; fi
  if ps -eo pid=,args= 2>/dev/null | awk '/refc_v3_train|supervise_run/ && !/awk/ {f=1} END{exit !f}'; then echo "[v1] a trainer / supervisor process is alive on this host (the unified-memory pool is shared)"; bad=6; fi
  local n; n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]'); [ "${n:-0}" -eq 0 ] || { echo "[v1] $n compute app(s) on the GPU"; bad=6; }
  local fr av; fr=$(df -BG --output=avail "$(dirname "$OUT")" 2>/dev/null | tail -1 | tr -dc 0-9); av=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null)
  echo "[v1] free disk ${fr:-?} GB (need $MIN_FREE_GB), MemAvailable ${av:-?} GB (need $MIN_AVAIL_GB; MEASURED roll peak CUDA 1.25 GiB on the camblind eval roll, E3_R9_camblind/blind_roll_s0.json)"
  [ "${fr:-0}" -ge "$MIN_FREE_GB" ] || bad=6; [ "${av:-0}" -ge "$MIN_AVAIL_GB" ] || bad=6
  [ "$DRY" = 1 ] && { echo "[v1] (dry) preflight status bad=$bad; a dry run continues"; return 0; }
  [ "$bad" -eq 0 ] && { ev PREFLIGHT-OK ""; return 0; }
  ev PREFLIGHT-FAIL "bad=$bad"; exit $(( bad == 1 ? 5 : bad ))
}

# ------------------------------------------------------------------------------------------------------------------------------- inputs
inputs() {
  X mkdir -p "$OUT" "$PRIV" "$LOGS"
  local ids="${V1_IDS_FILE:-$PRIV/train4572_ids.txt}"
  if [ -z "${V1_IDS_FILE:-}" ]; then      # ids = the 4572 *.v2ep.pt names of the train cache (read at run time; raw ids never leave $PRIV)
    X bash -c "ls '$TRAIN_CACHE' | sed -n 's/\\.v2ep\\.pt\$//p' | sort > '$ids'"
  fi
  X env PYTHONPATH="$OPS" "$PY" -X utf8 "$KIT/r9_pr_v1.py" select --ids "$ids" --out-dir "$PRIV" --eval-ids "$EVAL_IDS" --expect aed6d0dc28d8 || { ev SELECT-FAIL "digest != aed6d0dc28d8 or overlap (rc $?)"; exit 3; }
  X cp "$PRIV/train300_sha12.json" "$OUT/train300_sha12.json"
  X env PYTHONPATH="$OPS" "$PY" -X utf8 "$KIT/r9_pr_v1_train_inputs.py" windows --ids "$PRIV/train300_ids.txt" --cache "$TRAIN_CACHE" --out "$PRIV/windows_train300.json" || exit 3
  X env PYTHONPATH="$OPS" "$PY" -X utf8 "$KIT/r9_pr_v1_train_inputs.py" remap --base "$R9E3_REMAP" --out "$PRIV/remap_train.json" || exit 3
  X env PYTHONPATH="$OPS" "$PY" -X utf8 "$KIT/r9_pr_v1_train_inputs.py" config --src "$CFG" --out "$PRIV/config_train_md5.json" || exit 3
  # camblind's EVAL_REMAP is a relative path under cwd: one cwd per roll (eval: E3's stock remap; train: the train remap)
  X mkdir -p "$PRIV/cwd_eval/$(dirname "$CB_REMAP_REL")" "$PRIV/cwd_train/$(dirname "$CB_REMAP_REL")"
  X cp "$R9E3_REMAP" "$PRIV/cwd_eval/$CB_REMAP_REL"
  X cp "$PRIV/remap_train.json" "$PRIV/cwd_train/$CB_REMAP_REL"
  ev INPUTS-OK "train300 + windows + remap + config in $PRIV"
}

# ------------------------------------------------------------------------------------------------------------------------------- the rolls (one lock hold)
LOCK_HELD=0
take_lock() { if [ "$DRY" = 1 ]; then echo "[dry] flock -w $LOCK_MAX_S $LOCKF (ONE hold for all rolls of this phase)"; return 0; fi; command -v flock >/dev/null 2>&1 || { echo "[v1] no flock" >&2; return 1; }; exec 9>"$LOCKF" || return 1; flock -w "$LOCK_MAX_S" 9 || return 1; LOCK_HELD=1; }
release_lock() { [ "$LOCK_HELD" = 1 ] && { exec 9>&-; LOCK_HELD=0; }; }
roll_one() {   # $1 = label  $2 = cwd  $3 = config  $4 = windows json  $5 = bank out  $6 = dump dir  $7 = out json  $8 = seed  [$9... extra camblind_roll_r9.py args, placed BEFORE the `--` (MM 2026-12-06: after it they reached the child roller and failed)]
  local lab="$1" cwd="$2" cfg="$3" win="$4" bank="$5" dump="$6" oj="$7" seed="$8"; shift 8
  if [ "$DRY" != 1 ] && [ -s "$oj" ] && [ -s "$dump/manifest.json" ] && [ -s "$bank" ]; then ev ROLL-SKIP "$lab: $oj exists"; return 0; fi
  ev ROLL-START "$lab seed $seed"
  X mkdir -p "$(dirname "$bank")" "$LOGS"
  if [ "$DRY" = 1 ]; then echo "[dry] cd $cwd && renv ... $PY -X utf8 $R2OPS/camblind_roll_r9_e2.py --camblind-script $CB_SCRIPT --camera identity --ztac-out $bank --require-seal $* -- --ckpt $CK --config $cfg --seed $seed --dump-dir $dump --windows-json $win --device cuda --out-json $oj --os-only"; return 0; fi
  # V1 FIX (2026-12-06): a TRAIN roll goes through r9_pr_v1_launch.py, which points run_battery_r7.KIT_EVAL/KIT_LABELS at the train cache/labels named in the train remap
  # (the child takes no --episodes, and r7_roll.py:396 refuses --episodes != targs.eval_cache).  The eval roll is unchanged (E3's stock remap, KIT_EVAL = eval139).
  local lau=("$R2OPS/camblind_roll_r9_e2.py")
  if [ "$cwd" = "$PRIV/cwd_train" ]; then lau=("$KIT/r9_pr_v1_launch.py" --remap-json "$PRIV/remap_train.json" --launcher "$R2OPS/camblind_roll_r9_e2.py" --); fi
  ( cd "$cwd" && REMAP_FOR_ROLL="$cwd/$CB_REMAP_REL" renv "$PYPATH" "$PY" -X utf8 "${lau[@]}" --camblind-script "$CB_SCRIPT" --camera identity --ztac-out "$bank" --require-seal "$@" -- \
      --ckpt "$CK" --config "$cfg" --seed "$seed" --dump-dir "$dump" --windows-json "$win" --device cuda --out-json "$oj" --os-only > "$LOGS/$lab.out" 2> "$LOGS/$lab.err" ); local rc=$?
  if [ "${SMOKE_RUN:-0}" = 1 ]; then [ -s "$bank" ] || { ev ROLL-FAIL "$lab rc=$rc: no bank (a smoke stop writes the bank and hard-exits; roll json / dump may be absent)"; return 3; }; ev ROLL-DONE "$lab rc=$rc (smoke)"; return 0; fi
  [ -s "$oj" ] && [ -s "$dump/manifest.json" ] && [ -s "$bank" ] || { ev ROLL-FAIL "$lab rc=$rc (read $LOGS/$lab.err)"; return 3; }
  ev ROLL-DONE "$lab rc=$rc"
}
smoke() {
  take_lock || { ev NOLOCK "smoke"; exit 6; }; trap release_lock EXIT
  rm -rf "${OUT:?}/smoke" 2>/dev/null; SMOKE_RUN=1
  roll_one smoke_train "$PRIV/cwd_train" "$PRIV/config_train_md5.json" "$PRIV/windows_train300.json" "$OUT/smoke/ztac_smoke.npz" "$OUT/smoke/dump" "$OUT/smoke/roll.json" 0 --smoke-stop-after 12 || exit 3
  [ "$DRY" = 1 ] && return 0
  # V1 FIX (2026-12-06): a smoke stop hard-exits BEFORE the dump manifest is written (MEASURED: smoke/dump holds only ABLATION.txt + decisions/), so the clips are read from the BANK:
  # e_i indexes the manifest of the cache the roll opened (the train cache when the remap took), t is the window start (ws = t + W - 1, W = 8).
  PYTHONPATH="$T/stack" "$PY" -X utf8 -c "
import json,numpy as np
from tanitad.data.v2_dataset import load_or_build_manifest
z=np.load('$OUT/smoke/ztac_smoke.npz',allow_pickle=True)
print('smoke: bank rows',len(z['t']),'z',z['z_tac'].shape)
assert len(z['t'])>0, 'empty bank'
ids=set(open('$PRIV/train300_ids.txt').read().split()); ev=set(open('$EVAL_IDS').read().split())
cid=[str(c) for c in load_or_build_manifest('$TRAIN_CACHE', verbose=False)['clip_id']]
got={cid[int(e)] for e in z['e_i']}
assert got and got<=ids and not (got&ev), 'smoke bank clips are not train300 clips'
w=json.load(open('$PRIV/windows_train300.json'))
bad=[(int(e),int(t)) for e,t in zip(z['e_i'],z['t']) if int(t)+7 not in w[cid[int(e)]]]
assert not bad, f'{len(bad)} banked windows are not in windows_train300: {bad[:3]}'
print('smoke OK: %d rows, %d clip(s), every one a train300 clip, none an eval139 clip, every window in windows_train300' % (len(z['t']), len(got)))
" || { ev SMOKE-FAIL "bank clips are not train300 (the remap did not take), a window is off-grid, or the bank is empty"; exit 3; }
  ev SMOKE-OK ""
}
roll() {
  take_lock || { ev NOLOCK "roll"; exit 6; }; trap release_lock EXIT
  # eval139: the identity z_tac bank (seed-independent, L-5) + the seed-0 identity dump.  Windows = E3's own eval windows file.
  roll_one eval139_identity_s0 "$PRIV/cwd_eval" "$CFG" "$EVAL_WINDOWS_S0" "$OUT/eval139/ztac_eval.npz" "$OUT/eval139/dump_s0" "$OUT/eval139/roll_s0.json" 0 || exit 3
  if [ "${V1_ZCHECK:-0}" = 1 ]; then roll_one eval139_identity_s1 "$PRIV/cwd_eval" "$CFG" "$R9E3_OUT/E3_R9_pf/windows_s1.json" "$OUT/eval139/ztac_eval_s1.npz" "$OUT/eval139/dump_s1" "$OUT/eval139/roll_s1.json" 1 || exit 3; fi
  roll_one train300_identity "$PRIV/cwd_train" "$PRIV/config_train_md5.json" "$PRIV/windows_train300.json" "$OUT/train300/ztac_train.npz" "$OUT/train300/dump" "$OUT/train300/roll.json" 0 || exit 3
  ev ALL-ROLLS-DONE "bank + dumps under $OUT; the CPU fits run on the dev box (V1_RUNBOOK step 4)"
}
case "$PHASE" in
  preflight) preflight;;
  inputs) preflight; inputs;;
  smoke) preflight; inputs; smoke;;
  roll) preflight; if [ "$DRY" != 1 ]; then [ -s "$PRIV/windows_train300.json" ] || { echo "[v1] run the inputs phase first" >&2; exit 5; }; grep -q SMOKE-OK "$OUT/V1_STATUS.txt" 2>/dev/null || { echo "[v1] the smoke phase has not passed (no SMOKE-OK in V1_STATUS.txt)" >&2; exit 5; }; fi; roll;;
  all) preflight; inputs; smoke; roll;;
esac
exit 0
