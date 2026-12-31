#!/usr/bin/env bash
# r10rl_stage2.sh -- the R10-RL STAGE-2 read kit (seal v2 D7): after the pilot has finished, dump the two sets at the two seeds for both arms, check the famext frame,
# run the reader on the run's own halt / dose records, and STOP.  THE FIRE, THE SCORING OF NAVTEST (stage 3) AND THE VERDICT TEXT ARE NOT IN THIS KIT.
#
#   r10rl_stage2.sh [--dry-run] STAGE --code DIR --commit SHA40 --run-dir DIR --rl-ckpt F [--work DIR] [--go-file F] [--config CFG] [--rl-config CFG]
#                   [--frame-n N --tol-m X] [--no-frame-check] [--out-root DIR]
#   STAGE: dumps | frame | read | all        (all = dumps, frame, read)
#
#   dumps   r10rl_probe.py --mode sample --chains off --full-fan --family-inputs, EIGHT dumps: set {sample, hold} x arm {base, rl} x inference seed {0, 1}   GPU, ESTIMATED 8-16 h in all
#   frame   r10rl_famext_frame.py check   cache-frame vs logged-future residual of the sample base dump, seed 0                                                CPU, ESTIMATED < 10 min
#   read    r10rl_read.py                 the eight dumps + <run-dir>/halt_status.json + <run-dir>/DOSE.json -> read.json; refuses unless the frame check PASSED       CPU, ESTIMATED 5-20 min
#
# INPUTS.  --rl-ckpt: the RL run's FINAL EMA checkpoint (`ckpt_ema_<u>.pt`, the layout the in-run probe writes; LITERALS row 14).  The base arm is A1X-C: R10RL_IN_INIT (the init
# checkpoint the run was built from).  --run-dir: the run's output directory (halt_status.json, DOSE.json, config.json).  Environment (paths on Thor):
#   R10RL_S2_SAMPLE_TOKENS  the 2,089-token selection-sample list      R10RL_S2_HOLD_TOKENS  the RL-HOLD list under the cap of 50 per log (about 3,968; LITERALS row 3b)
#   R10RL_IN_INIT R10RL_IN_PROBE_CODE R10RL_IN_METRIC_CACHE R10RL_IN_PDM_CODE_DIR R10RL_BRIDGE_CONFIG R7CODE   (as r10rl_prelaunch.sh)
#   THE SAMPLE SET HAS ITS OWN SCENES (MM 2026-12-21, after a live refusal "2089 of 2089 asked tokens are not in --inputs"): the selection sample is not in the
#   pool's inputs or bank, so its four dumps replace the bridge argv's --inputs / --bank1 / --bank1-kind / --v2ep-manifest / --v2ep-rigs / --logs-root with
#   R10RL_S2_SAMPLE_INPUTS  R10RL_S2_SAMPLE_BANK  R10RL_S2_SAMPLE_BANK_KIND (default navtest)  R10RL_S2_SAMPLE_LOGS, and read R10RL_S2_SAMPLE_METRIC_CACHE
#   instead of R10RL_IN_METRIC_CACHE (stage 0's sample probe: thor_r10rl_stage0.sh b_probe_sample).  The hold set keeps the bridge argv and R10RL_IN_METRIC_CACHE.
#   The frame check reads the sample base dump, so it reads R10RL_S2_SAMPLE_METRIC_CACHE too.
# The bridge argv comes from <probe-code>/probe_bridge.json (the file the in-run probe and the base dump already share); fixed arguments are appended LAST.
# --config: A1X-C's bridge config (base arm; default R10RL_BRIDGE_CONFIG).  --rl-config: the RL arm's bridge config, default THE --config NAMED IN
# <probe-code>/probe_bridge.json (the split bridge config: A1X-C's bridge config + --r10-rl-split, the file the in-run probe and stage 3 load).
# NOT the run's config.json: its argv names the RL trainer's agent-join files, which the eval loader refuses (MM 2026-12-21, live refusal).
# SEEDS: seed 0 = `--arm R8_LEGAL`, seed 1 = `--arm R8_LEGAL_s1` (the probe derives its scene noise from the arm name: stage 0's convention).
# FRAME CHECK: `--frame-n N --tol-m X` have NO default (the PI's / the card's numbers).  `read` refuses without a PASS record unless `--no-frame-check`, which runs the read and
# writes DK_NOT_QUOTABLE.txt next to read.json: the distance-keeping rows may then not be quoted.
#
# GO FILES.  Every live stage needs `--go-file F`: an existing, non-empty file the MASTER MIND writes with the PI's go for THIS step on Thor.  The kit never writes it.  Stage 2 starts
# only after the pilot has FINISHED (halt_status.json exists).  `--dry-run` prints every command, takes no lock, runs no Python, touches nothing, needs no go file.
# THOR GPU PROTOCOL as r10rl_prelaunch.sh (blocking lock <= 2 h, an EMPTY GPU under it, the gpu_lock token; verdicts from ARTIFACTS, never $?; python children close fds 9 and 200).
# This script deletes nothing and kills nothing; an existing dump or read.json is never overwritten (a dump dir that holds parts is RESUMED by the probe, which refuses another run's parts).
set -u
DRY=0; if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
STAGE="${1:-}"; shift || true
export MSYS_NO_PATHCONV=1
_VENV_PY=/home/nvidia/venvs/tanitad-train/bin/python
PY="${PYTHON:-$( [ -x "$_VENV_PY" ] && echo "$_VENV_PY" || echo python3 )}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && { pwd -W 2>/dev/null || pwd; })"
LOCKF=/home/nvidia/refcv7_post/thor_gpu.lock
OUTROOT="${OUT_ROOT:-/home/nvidia/r8ns/nt}"
CODE=""; COMMIT=""; WORK=""; GO=""; CFG="${R10RL_BRIDGE_CONFIG:-}"; RLCFG=""; RUNDIR=""; RLCKPT=""; FRAMEN=""; TOLM=""; NOFRAME=0
while [ $# -gt 0 ]; do case "$1" in
  --code) CODE="$2"; shift 2;; --commit) COMMIT="$2"; shift 2;; --work) WORK="$2"; shift 2;; --go-file) GO="$2"; shift 2;;
  --config) CFG="$2"; shift 2;; --rl-config) RLCFG="$2"; shift 2;; --run-dir) RUNDIR="$2"; shift 2;; --rl-ckpt) RLCKPT="$2"; shift 2;;
  --frame-n) FRAMEN="$2"; shift 2;; --tol-m) TOLM="$2"; shift 2;; --no-frame-check) NOFRAME=1; shift;; --out-root) OUTROOT="$2"; shift 2;;
  *) echo "REFUSED: unknown argument $1"; exit 2;; esac; done

say() { echo "[r10rl-stage2:$STAGE] $*"; }
die() { say "REFUSED: $*"; echo "ZZR10RLSTAGE2-REFUSEDZZ"; exit 10; }
pyval() { "$PY" -c "$1" "${@:2}" 9>&- 200>&- | tr -d '\r'; }
need_file() { [ -s "$1" ] || die "missing or empty: $1 ($2)"; }
VALID="dumps frame read all"
case " $VALID " in *" $STAGE "*) ;; *) echo "usage: r10rl_stage2.sh [--dry-run] {dumps|frame|read|all} --code DIR --commit SHA40 --run-dir DIR --rl-ckpt F [--work DIR] [--go-file F] [--config CFG] [--rl-config CFG] [--frame-n N --tol-m X] [--no-frame-check]"; exit 2;; esac
[ -n "$CODE" ] || die "--code DIR (the shipped launch tree) is required"
[ -n "$RUNDIR" ] || die "--run-dir DIR (the finished pilot's output directory) is required"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || die "--commit must be 40 lowercase hex digits"
C12="${COMMIT:0:12}"
[ -n "$WORK" ] || WORK="$OUTROOT/r10rl_kit/$C12"
SCRIPTS="$CODE/stack/scripts"; KIT="$HERE"; [ -f "$KIT/r10rl_read.py" ] || KIT="$SCRIPTS"
GITARGV="$CODE/stack/ops/runs.d/nt-r10rl-s0.argv.json"
S2="$WORK/stage2"; DUMPS="$S2/dumps"; READ="$S2/read.json"; FREC="$S2/frame_record.json"
INIT="${R10RL_IN_INIT:-}"; PCODE="${R10RL_IN_PROBE_CODE:-}"
export PYTHONPATH="$CODE/stack:$SCRIPTS:$CODE/taniteval${PYTHONPATH:+:$PYTHONPATH}"
SETS="sample hold"; ARMS="base rl"; SEEDS="0 1"

HAVE_LOCK=0; TOK=""
live_guard() { [ "$DRY" = 1 ] && return 0; [ -n "$GO" ] && [ -s "$GO" ] || die "no --go-file (an existing non-empty file the Master Mind writes with the PI's go for this Thor step; this kit never writes it)"; }
gpu_take() {
  [ "$HAVE_LOCK" = 1 ] && return 0
  exec 9>"$LOCKF"; say "waiting for the Thor GPU lock (blocking, <= 2 h)"; flock -w 7200 9 || die "the Thor GPU lock stayed held for 2 h"
  NAPPS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')"
  [ "$NAPPS" = 0 ] || die "the GPU is not empty under the lock ($NAPPS compute app(s)): never share the GPU"
  HAVE_LOCK=1
  if [ -n "${R7CODE:-}" ] && [ -f "$R7CODE/gpu_lock.py" ]; then
    export R7_GPU_LOCK="$WORK/r10rl_gpu_token.lock"
    TOK="$("$PY" -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('r10rl-stage2',0,log=lambda m:None) or 'NONE')" 9>&- 200>&- 2>/dev/null | tail -n 1)"
    [ -n "$TOK" ] && [ "$TOK" != NONE ] || die "gpu_lock.acquire gave no token (the bridge's cuda path refuses without one)"
    export R10RL_GPU_LOCK_TOKEN="$TOK"
    trap '"$PY" -c "import sys; sys.path.insert(0,\"$R7CODE\"); import gpu_lock; gpu_lock.release(\"$TOK\")" >/dev/null 2>&1 9>&- 200>&-' EXIT
  else die "R7CODE (the dir with gpu_lock.py) is not set: the bridge's cuda path needs the gpu_lock token"; fi
}
run() { if [ "$DRY" = 1 ]; then say "DRY: $*"; return 0; fi; mkdir -p "$(dirname "$LOGF")"; "$@" > "$LOGF" 2>&1 9>&- 200>&-; cat "$LOGF"; }
marker() { [ "$DRY" = 1 ] && return 0; grep -q "$1" "$LOGF" || die "the step did not print its marker $1 (see $LOGF)"; }
dump_dir() { echo "$DUMPS/$1_$2_s$3"; }                    # set arm seed

# ------------------------------------------------------------------------------------------------ the steps
st_dumps() {
  live_guard
  local lpy tokvar tokfile ckpt cfg arm d
  if [ "$DRY" = 1 ]; then lpy="<--r10-label-python of the git argv>"; [ -n "$RLCFG" ] || RLCFG="<the --config of probe_bridge.json>"
  else
    need_file "$RUNDIR/halt_status.json" "the pilot has not finished: the trainer writes it on EVERY ending"
    need_file "$RLCKPT" "--rl-ckpt: the RL run's final EMA checkpoint"; need_file "$INIT" "R10RL_IN_INIT: A1X-C's checkpoint (the base arm)"
    need_file "$PCODE/probe_bridge.json" "R10RL_IN_PROBE_CODE/probe_bridge.json"
    [ -n "$RLCFG" ] || RLCFG="$(pyval 'import json,sys; a=json.load(open(sys.argv[1]))["argv"]; print(a[a.index("--config")+1])' "$PCODE/probe_bridge.json")"
    need_file "$RLCFG" "--rl-config (default: the --config of probe_bridge.json, the split bridge config)"; [ -n "$CFG" ] || die "--config / R10RL_BRIDGE_CONFIG (A1X-C's bridge config.json) is required"; need_file "$CFG" "A1X-C's bridge config"
    need_file "${R10RL_S2_SAMPLE_TOKENS:-}" "R10RL_S2_SAMPLE_TOKENS"; need_file "${R10RL_S2_HOLD_TOKENS:-}" "R10RL_S2_HOLD_TOKENS"; need_file "$PCODE/probe_bridge.json" "R10RL_IN_PROBE_CODE/probe_bridge.json"
    need_file "${R10RL_S2_SAMPLE_INPUTS:-}" "R10RL_S2_SAMPLE_INPUTS (the sample's own inputs: the sample is not in the pool's)"
    for v in R10RL_S2_SAMPLE_BANK R10RL_S2_SAMPLE_LOGS R10RL_S2_SAMPLE_METRIC_CACHE R10RL_IN_METRIC_CACHE; do [ -d "${!v:-}" ] || die "$v is not a directory: ${!v:-<unset>}"; done
    lpy="$(pyval 'import json,sys; a=json.load(open(sys.argv[1]))["argv"]; print(a[a.index("--r10-label-python")+1])' "$GITARGV")"
    mkdir -p "$S2"; pyval 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["argv"]))' "$PCODE/probe_bridge.json" > "$S2/bridge_argv.txt"
    gpu_take
  fi
  local SIDE=(); [ "$DRY" = 1 ] && SIDE=("<the argv of $PCODE/probe_bridge.json>") || { tr -d '\r' < "$S2/bridge_argv.txt" > "$S2/bridge_argv.lf.txt"; mapfile -t SIDE < "$S2/bridge_argv.lf.txt"; }
  local SIDE_S=() i=0 side=() mc=""                       # the sample set: the bridge argv minus its scene source, plus the sample's own
  while [ "$i" -lt "${#SIDE[@]}" ]; do case "${SIDE[$i]}" in --inputs|--bank1|--bank1-kind|--v2ep-manifest|--v2ep-rigs|--logs-root|--metric-cache) i=$((i + 2));; *) SIDE_S+=("${SIDE[$i]}"); i=$((i + 1));; esac; done
  SIDE_S+=(--inputs "${R10RL_S2_SAMPLE_INPUTS:-<sample-inputs>}" --bank1 "${R10RL_S2_SAMPLE_BANK:-<sample-bank>}" --bank1-kind "${R10RL_S2_SAMPLE_BANK_KIND:-navtest}" --logs-root "${R10RL_S2_SAMPLE_LOGS:-<sample-logs>}")
  for set in $SETS; do for arm in $ARMS; do for seed in $SEEDS; do
    d="$(dump_dir "$set" "$arm" "$seed")"
    if [ "$set" = sample ]; then tokfile="${R10RL_S2_SAMPLE_TOKENS:-}"; side=("${SIDE_S[@]}"); mc="${R10RL_S2_SAMPLE_METRIC_CACHE:-}"
    else tokfile="${R10RL_S2_HOLD_TOKENS:-}"; side=("${SIDE[@]}"); mc="${R10RL_IN_METRIC_CACHE:-}"; fi
    if [ "$arm" = base ]; then ckpt="$INIT"; cfg="${CFG:-<config>}"; else ckpt="$RLCKPT"; cfg="$RLCFG"; fi
    if [ "$seed" = 0 ]; then armname=R8_LEGAL; else armname=R8_LEGAL_s1; fi
    if [ "$DRY" != 1 ] && grep -qs "ZZR10RL_DONE" "$S2/log/dump_$(basename "$d").log"; then say "$d already complete (marker in its log): skipped"; continue; fi
    LOGF="$S2/log/dump_$(basename "$d").log"
    run "$PY" "$SCRIPTS/r10rl_probe.py" --parity-n 0 --label-backend pdm --label-workers 10 --label-python "$lpy" --pdm-code-dir "${R10RL_IN_PDM_CODE_DIR:-}" --metric-cache "$mc" \
        "${side[@]}" --config "$cfg" --arm "$armname" --ckpt "$ckpt" --out "$d" --tokens-file "$tokfile" --mode sample --chains off --full-fan --family-inputs --go-file "${GO:-<go-file>}"
    marker ZZR10RL_DONE
  done; done; done
  say "dumps: ${SETS// /,} x ${ARMS// /,} x seeds ${SEEDS// /,} -> $DUMPS"
}
st_frame() {
  live_guard
  [ -n "$FRAMEN" ] && [ -n "$TOLM" ] || die "--frame-n N and --tol-m X are required (no default: the PI's / the card's numbers)"
  [ "$DRY" = 1 ] || { need_file "$(ls "$(dump_dir sample base 0)"/part_*.npz 2>/dev/null | head -n 1)" "run dumps first"; [ ! -e "$FREC" ] || die "$FREC exists: a frame record is never rewritten"; }
  LOGF="$S2/log/frame.log"
  # --logs-root (MM 2026-12-21, live UNREADABLE): the NAVSIM v1.1 cache has no human trajectory, so the human future comes from the sample's own NAVSIM logs
  [ "$DRY" = 1 ] || [ -d "${R10RL_S2_SAMPLE_LOGS:-}" ] || die "R10RL_S2_SAMPLE_LOGS is not a directory: the frame check reads the human future from the NAVSIM logs"
  run "$PY" "$KIT/r10rl_famext_frame.py" check --dump "$(dump_dir sample base 0)" --metric-cache "${R10RL_S2_SAMPLE_METRIC_CACHE:-}" --logs-root "${R10RL_S2_SAMPLE_LOGS:-<sample-logs>}" \
      --n "$FRAMEN" --tol-m "$TOLM" --out "$FREC"
  if [ "$DRY" != 1 ] && ! grep -q "ZZR10RL_FRAME_OKZZ" "$LOGF"; then say "the frame check did NOT pass (see $FREC): distance keeping is NOT quotable"; echo "ZZR10RLSTAGE2-FRAME-NOTPASSZZ"; exit 11; fi
}
st_read() {
  live_guard
  local d args=()
  for set in $SETS; do for arm in $ARMS; do for seed in $SEEDS; do d="$(dump_dir "$set" "$arm" "$seed")"; args+=(--"$set"-"$arm"-s"$seed" "$d"); done; done; done
  if [ "$DRY" != 1 ]; then
    need_file "$RUNDIR/halt_status.json" "the run's halt record (trainer-written on every ending)"; need_file "$RUNDIR/DOSE.json" "the run's dose record"
    [ ! -e "$READ" ] || die "$READ exists: a read is never rewritten"
    for set in $SETS; do for arm in $ARMS; do for seed in $SEEDS; do ls "$(dump_dir "$set" "$arm" "$seed")"/part_*.npz >/dev/null 2>&1 || die "no dump parts in $(dump_dir "$set" "$arm" "$seed") (run dumps first)"; done; done; done
    if [ "$NOFRAME" = 0 ]; then
      need_file "$FREC" "run the frame stage first: distance keeping needs a PASS frame record (or pass --no-frame-check and do not quote it)"
      [ "$(pyval 'import json,sys; print(json.load(open(sys.argv[1])).get("verdict"))' "$FREC")" = PASS ] || die "the frame record is not PASS: distance keeping is not quotable (--no-frame-check reads anyway)"
    fi
  fi
  LOGF="$S2/log/read.log"
  run "$PY" "$KIT/r10rl_read.py" "${args[@]}" --halt "$RUNDIR/halt_status.json" --dose "$RUNDIR/DOSE.json" --taniteval-dir "$CODE/taniteval" --out "$READ"
  marker ZZR10RL_READ
  if [ "$NOFRAME" = 1 ] && [ "$DRY" != 1 ]; then echo "distance keeping NOT quotable: the famext frame check was not passed (--no-frame-check)" > "$S2/DK_NOT_QUOTABLE.txt"; say "DK_NOT_QUOTABLE.txt written"; fi
  say "STOP: read.json is the reader's output; the verdict, stage 3 (navtest) and any claim are the Master Mind's and the PI's"
}

say "mode=$([ "$DRY" = 1 ] && echo dry-run || echo live) code=$CODE commit=$C12 work=$WORK run-dir=$RUNDIR"
case "$STAGE" in dumps) st_dumps;; frame) st_frame;; read) st_read;; all) st_dumps; st_frame; st_read;; esac
echo "ZZR10RLSTAGE2-${STAGE}-DONEZZ"
