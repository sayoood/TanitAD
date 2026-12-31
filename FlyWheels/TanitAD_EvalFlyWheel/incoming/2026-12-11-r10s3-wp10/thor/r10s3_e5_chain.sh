#!/bin/bash
# r10s3_e5_chain.sh MODE -- MM ACTION on Thor (GPU, short).  MODE = DRY | RUN.   (R10S3 E-5 / PI Q8 on the TRAINED models, WP17; modelled on r10s3_hier_aux_chain.sh)
# For each MODEL in $MODELS runs stack/scripts/measure_r10_e5.py (the situation-query -> action-query mixing measurement; a MEASUREMENT, never a gate) and writes
# $OUT_DIR/e5/<arm>.json (+ <arm>.log), then $OUT_DIR/e5/e5_record.json (every input md5, argv, durations, tools commit).
# WAITS (bash loop, NO Python before the wait ends) for ZZHIERAUX-DONE in $HIERAUX_STATUS (default $OUT_DIR/hier_aux_chain.status) AND no trainer process
# (/proc cmdline match on TRAINER_PATTERNS); then takes the Thor GPU lock (flock, blocking, bounded; the GPU must be empty under it) and re-checks the trainer.
# DRY: every refusal check, prints every command, runs / writes nothing.  RUN: refusals, wait, lock, one measurement per model, record.
# Markers: ZZE5-DONE records=.. | ZZE5-REFUSE_<why> | ZZE5-STEP <name> | ZZE5-DRY-END.   Progress lines never carry failure words.
#
# REQUIRED (no default): TOOLS_TREE (dir with stack/scripts/measure_r10_e5.py + TREE_COMMIT.txt)   PYTHON (Thor /home/nvidia/venvs/tanitad-train/bin/python, 3.12)
#   OUT_DIR (the WP10 out dir /home/nvidia/r8ns/nt/labels/r10_s3)   INPUT_MD5S (md5sum-format file: the md5 of EVERY ckpt and config named in MODELS; the guard has nothing to guard against otherwise)
# Optional: MODELS (newline separated "arm|ckpt|config"; default = the three below, under RUNS_ROOT=/home/nvidia/r8ns/nt/runs)
#   BLOBS (git blob list of TOOLS_TREE, verified like the hier-aux chain if given)  N_WINDOWS=64 BATCH=8 SEED=0  HIERAUX_STATUS=  LOCK_FILE=/home/nvidia/refcv7_post/thor_gpu.lock  LOCK_WAIT_SEC=7200
#   NVIDIA_SMI=nvidia-smi  DEVICE=cuda  MIN_FREE_GB=1  WAIT_SEC=60  WAIT_MAX_SEC=43200  TRAINER_PATTERNS="refc_v3_train.py v8f_mini_train.py refcv8_train.py"  PROC_ROOT=/proc
set -u
MODE=${1:-}
case "$MODE" in DRY|RUN) ;; *) echo "ZZE5-REFUSE_bad_mode '$MODE' (usage: r10s3_e5_chain.sh DRY|RUN)"; exit 9;; esac
RUNS_ROOT=${RUNS_ROOT:-/home/nvidia/r8ns/nt/runs}
DEFAULT_MODELS="nt-a1x-cont-s0|$RUNS_ROOT/nt-a1x-cont-s0/ckpt_ema_21837.pt|$RUNS_ROOT/nt-a1x-cont-s0/config.json
nt-a1-s0|$RUNS_ROOT/nt-a1-s0/model_ema.pt|$RUNS_ROOT/nt-a1-s0/config.json
nt-r10wps-s0|$RUNS_ROOT/nt-r10wps-s0/ckpt_ema_21837.pt|$RUNS_ROOT/nt-r10wps-s0/config.json"
MODELS=${MODELS:-$DEFAULT_MODELS}
N_WINDOWS=${N_WINDOWS:-64}; BATCH=${BATCH:-8}; SEED=${SEED:-0}; DEVICE=${DEVICE:-cuda}
LOCK_FILE=${LOCK_FILE:-/home/nvidia/refcv7_post/thor_gpu.lock}; LOCK_WAIT_SEC=${LOCK_WAIT_SEC:-7200}; NVIDIA_SMI=${NVIDIA_SMI:-nvidia-smi}
MIN_FREE_GB=${MIN_FREE_GB:-1}; WAIT_SEC=${WAIT_SEC:-60}; WAIT_MAX_SEC=${WAIT_MAX_SEC:-43200}
TRAINER_PATTERNS=${TRAINER_PATTERNS:-"refc_v3_train.py v8f_mini_train.py refcv8_train.py"}; PROC_ROOT=${PROC_ROOT:-/proc}
export PYTHONDONTWRITEBYTECODE=1

STATUS=""
st() { echo "$*"; [ -n "$STATUS" ] && [ -d "$(dirname "$STATUS")" ] && echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; return 0; }
refuse() { st "ZZE5-REFUSE_$1 ${2:-}"; exit "${3:-10}"; }
need() { eval "v=\${$1:-}"; [ -n "$v" ] || refuse "missing_var_$1" "(required variable, no default)" 9; }

for v in TOOLS_TREE PYTHON OUT_DIR INPUT_MD5S; do need $v; done
case "$N_WINDOWS$BATCH$SEED$LOCK_WAIT_SEC$MIN_FREE_GB$WAIT_SEC$WAIT_MAX_SEC" in *[!0-9]*) refuse bad_number "N_WINDOWS/BATCH/SEED/LOCK_WAIT_SEC/MIN_FREE_GB/WAIT_SEC/WAIT_MAX_SEC must be integers" 9;; esac
[ "$N_WINDOWS" -ge 2 ] && [ "$BATCH" -ge 2 ] || refuse bad_number "N_WINDOWS and BATCH must be >= 2 (a swap needs another window)" 9
OUT_DIR=${OUT_DIR%/}
HIERAUX_STATUS=${HIERAUX_STATUS:-$OUT_DIR/hier_aux_chain.status}
E5_DIR=$OUT_DIR/e5; RECORD=$E5_DIR/e5_record.json
[ "$MODE" = RUN ] && STATUS=$OUT_DIR/e5_chain.status
RUNNER=$TOOLS_TREE/stack/scripts/measure_r10_e5.py

blob_sha() { { printf 'blob %s\0' "$(stat -c %s "$1")"; cat "$1"; } | sha1sum | cut -c1-40; }
verify_tree() {   # only when BLOBS is given: every listed file must match its blob sha
  [ -n "${BLOBS:-}" ] || return 0
  local bad=0 sha rel got
  while read -r sha rel; do
    [ -n "$rel" ] || continue
    [ -f "$TOOLS_TREE/$rel" ] || { st "ZZE5-REFUSE_tools_missing $rel"; bad=1; break; }
    got=$(blob_sha "$TOOLS_TREE/$rel"); [ "$got" = "$sha" ] || { st "ZZE5-REFUSE_tools_blob $rel want=$sha got=$got"; bad=1; break; }
  done < "$BLOBS"
  [ $bad = 0 ]
}
trainer_running() {   # first matching pid; /proc/*/cmdline, never pgrep -f (self-match)
  local d pid c p
  for d in "$PROC_ROOT"/[0-9]*; do
    pid=${d##*/}; [ "$pid" = "$$" ] || [ "$pid" = "$PPID" ] && continue
    [ -r "$d/cmdline" ] || continue
    c=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null) || continue
    for p in $TRAINER_PATTERNS; do case "$c" in *"$p"*) echo "$pid"; return 0;; esac; done
  done
  return 1
}
hieraux_done() { [ -f "$HIERAUX_STATUS" ] && grep -q 'ZZHIERAUX-DONE' "$HIERAUX_STATUS" 2>/dev/null; }
free_gb() { local d=$1; while [ ! -d "$d" ]; do d=$(dirname "$d"); done; df -Pk "$d" | awk 'NR==2{printf "%d", $4/1048576}'; }
want_md5() { awk -v p="$1" '{f=$2; sub(/^\*/,"",f); if (f==p) {print $1; exit}}' "$INPUT_MD5S"; }

[ -s "$INPUT_MD5S" ] || refuse no_md5_list "$INPUT_MD5S"
[ -f "$RUNNER" ] || refuse no_runner "$RUNNER"
[ -s "$TOOLS_TREE/TREE_COMMIT.txt" ] || refuse no_tree_commit "$TOOLS_TREE/TREE_COMMIT.txt"
TOOLS_COMMIT=$(head -c 40 "$TOOLS_TREE/TREE_COMMIT.txt")
[ -z "${BLOBS:-}" ] || [ -s "${BLOBS:-}" ] || refuse no_blob_list "${BLOBS:-}"
verify_tree || refuse tools_not_verified "tree $TOOLS_TREE vs ${BLOBS:-}" 11
[ -x "$PYTHON" ] || refuse no_python "$PYTHON"
NMOD=0; ARMS=""
while IFS='|' read -r arm ckpt cfg; do
  [ -n "$arm" ] || continue
  NMOD=$((NMOD+1)); ARMS="$ARMS $arm"
  [ -s "$ckpt" ] || refuse input_missing "$ckpt"
  [ -s "$cfg" ] || refuse input_missing "$cfg"
  for f in "$ckpt" "$cfg"; do
    want=$(want_md5 "$f"); [ -n "$want" ] || refuse md5_not_listed "$f (not in $INPUT_MD5S)"
    got=$(md5sum "$f" | cut -c1-32); [ "$got" = "$want" ] || refuse input_md5 "$f file $got != listed $want" 11
  done
  [ ! -e "$E5_DIR/$arm.json" ] || refuse output_exists "$E5_DIR/$arm.json (never overwritten; the MM decides)"
done <<< "$MODELS"
[ "$NMOD" -gt 0 ] || refuse no_models "MODELS is empty"
[ ! -e "$RECORD" ] || refuse output_exists "$RECORD (never overwritten; the MM decides)"
FREE=$(free_gb "$OUT_DIR"); [ "${FREE:-0}" -ge "$MIN_FREE_GB" ] || refuse low_disk "free ${FREE:-?} GB < floor $MIN_FREE_GB GB on $OUT_DIR"
st "r10s3_e5_chain mode=$MODE tools=$TOOLS_COMMIT models=$NMOD out=$E5_DIR free_gb=$FREE"

# ---- the commands (one definition, printed by DRY, run by RUN) ------------------------------------------------------------------------------ #
e5_cmd() { echo "env PYTHONPATH=$TOOLS_TREE/stack PYTHONDONTWRITEBYTECODE=1 nice -n 10 $PYTHON $RUNNER --config $3 --ckpt $2 --out $E5_DIR/$1.json --n-windows $N_WINDOWS --batch $BATCH --seed $SEED --device $DEVICE --split val"; }
if [ "$MODE" = DRY ]; then
  st "DRY_WAIT until $HIERAUX_STATUS holds ZZHIERAUX-DONE and no process cmdline under $PROC_ROOT matches: $TRAINER_PATTERNS (poll ${WAIT_SEC}s, max ${WAIT_MAX_SEC}s); then flock -w $LOCK_WAIT_SEC on $LOCK_FILE and an empty GPU ($NVIDIA_SMI)"
  st "DRY_NOW hieraux_done=$(hieraux_done && echo yes || echo no) trainer_pid=$(trainer_running || echo none)"
  while IFS='|' read -r arm ckpt cfg; do [ -n "$arm" ] && st "DRY_CMD $arm: $(e5_cmd "$arm" "$ckpt" "$cfg")"; done <<< "$MODELS"
  st "DRY_PLAN: one JSON per model under $E5_DIR, then $RECORD; no work dir, nothing is deleted"
  st "ZZE5-DRY-END"; exit 0
fi

# ---- WAIT (no Python), LOCK, re-check ------------------------------------------------------------------------------------------------------- #
mkdir -p "$E5_DIR" || refuse mkdir "$E5_DIR"
echo "$(date -u +%FT%TZ) r10s3_e5_chain mode=$MODE tools=$TOOLS_COMMIT models=$NMOD" >> "$STATUS"
wait_clear() {
  local t=0 pid
  while :; do
    if ! hieraux_done; then st "ZZE5-STEP wait_hier_aux_chain t=${t}s"
    elif pid=$(trainer_running); then st "ZZE5-STEP wait_trainer_exit pid=$pid t=${t}s"
    else return 0; fi
    [ "$WAIT_MAX_SEC" -gt 0 ] && [ "$t" -ge "$WAIT_MAX_SEC" ] && return 1
    sleep "$WAIT_SEC"; t=$((t+WAIT_SEC))
  done
}
T_START=$(date +%s)
wait_clear || refuse wait_timeout "after ${WAIT_MAX_SEC}s" 12
st "ZZE5-STEP wait_done waited=$(( $(date +%s) - T_START ))s"
verify_tree || refuse tools_not_verified "re-check after the wait" 11
st "ZZE5-STEP gpu_lock file=$LOCK_FILE max_wait=${LOCK_WAIT_SEC}s"
exec 9>"$LOCK_FILE" || refuse lock_open "$LOCK_FILE" 13
flock -w "$LOCK_WAIT_SEC" 9 || refuse lock_timeout "the Thor GPU lock stayed held for ${LOCK_WAIT_SEC}s" 13
NAPPS=$($NVIDIA_SMI --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \r' | grep -v '^$' | wc -l)
[ "$NAPPS" = 0 ] || refuse gpu_not_empty "$NAPPS compute app(s) under the lock: the GPU is never shared" 13
if p=$(trainer_running); then refuse trainer_started "pid $p after the lock" 13; fi
hieraux_done || refuse hier_aux_not_done "after the lock" 13

# ---- one measurement per model -------------------------------------------------------------------------------------------------------------- #
imd() { printf '{"path":"%s","bytes":%s,"md5":"%s"}' "$1" "$(stat -c %s "$1")" "$(md5sum "$1" | cut -c1-32)"; }
ENTRIES=""
while IFS='|' read -r arm ckpt cfg; do
  [ -n "$arm" ] || continue
  st "ZZE5-STEP measure arm=$arm"
  CMD=$(e5_cmd "$arm" "$ckpt" "$cfg"); M0=$(date +%s)
  ( eval "$CMD" ) < /dev/null 9>&- > "$E5_DIR/$arm.log" 2>&1; RC=$?
  M_S=$(( $(date +%s) - M0 ))
  [ "$RC" = 0 ] || refuse measure_rc "arm $arm rc=$RC; see $E5_DIR/$arm.log" 14
  [ -s "$E5_DIR/$arm.json" ] && grep -q '"schema": "r10-e5-v1"' "$E5_DIR/$arm.json" || refuse no_output "$E5_DIR/$arm.json" 14
  st "ZZE5-STEP measured arm=$arm secs=$M_S md5=$(md5sum "$E5_DIR/$arm.json" | cut -c1-32)"
  ENTRIES="$ENTRIES${ENTRIES:+,}"$'\n'"  {\"arm\":\"$arm\",\"ckpt\":$(imd "$ckpt"),\"config\":$(imd "$cfg"),\"output\":$(imd "$E5_DIR/$arm.json"),\"secs\":$M_S,\"argv\":\"$CMD\"}"
done <<< "$MODELS"
{
  printf '{\n "schema":"tanitad.r10s3_e5_record/1","written_utc":"%s","tools_commit":"%s","hier_aux_status":"%s","python":"%s",\n' "$(date -u +%FT%TZ)" "$TOOLS_COMMIT" "$HIERAUX_STATUS" "$PYTHON"
  printf ' "n_windows":%s,"batch":%s,"seed":%s,"device":"%s",\n "arms":[%s\n ]\n}\n' "$N_WINDOWS" "$BATCH" "$SEED" "$DEVICE" "$ENTRIES"
} > "$RECORD"
st "ZZE5-STEP record $RECORD"
st "ZZE5-DONE models=$NMOD record=$RECORD"
