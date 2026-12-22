#!/usr/bin/env bash
# r10rl_prelaunch.sh -- the R10-RL pilot's Thor kit, steps in the PI's order (B5; WPB_TRAINER_PLAN sec. 5, THOR_KIT_RUNBOOK.md):
#   fill -> basedump -> row9knots -> fillsmoke -> ktrl -> smoke   (= `all`)   ...   then, AFTER the MM has written the two pins and landed:   fillfinal -> gate   and STOP.  THE FIRE IS NOT IN THIS KIT.
#
#   r10rl_prelaunch.sh [--dry-run] STAGE --code DIR --commit SHA40 [--work DIR] [--go-file F] [--gate-go-file F] [--config CFG] [--out-root DIR]
#   STAGE: fill | basedump | row9knots | fillsmoke | ktrl | smoke | all | fillfinal | gate
#
#   fill       r10rl_fill.py --stage pre         verify + hash every named input (md5 / sha256 COMPUTED), write fills_pre.json                    CPU, ~1 min
#   basedump   r10rl_inrun_probe.py base-dump    the A1X-C base dump of the 1,000 probe tokens -> probe_base.npz (its sha256 fills the argv)     GPU, ESTIMATED 20-40 min
#   row9knots  r10rl_row9_knots.py run           A1X-C's DEPLOYED PICK knots on the 410 row-9 clips (LITERALS 9 / 15) -> row9/row9_knots.json     GPU, ESTIMATED 8-16 min
#   fillsmoke  r10rl_fill.py --stage smoke       the smoke argv (lr 0.0, steps 40, disarm halts, own --out)                                      CPU, seconds
#   ktrl       r10rl_ktrl.py select + run        KT-RL on 64 pool tokens + 3 RED arms -> ktrl_record.json (its sha256 closes R10RL-KTRL)         GPU, ~10 min (plan; ESTIMATED)
#   smoke      r10rl_zero_smoke.py run           40 updates at lr 0 -> k12_record.json (the K1 / K2 literals close R10RL-K12)                     GPU, ~16 min + build (LITERALS; ESTIMATED)
#   fillfinal  r10rl_fill.py --stage final       the argv that is bound and gated; REFUSES unless launch_gate's _R10RL_HALT / _R10RL_KTRL_SHA256 equal the two records    CPU, seconds
#   gate       launch_gate.py run (profile r10rl) G-LIVE + the mint; needs --gate-go-file (the PI's go for the MINT) and a closed-pin tree                               GPU, ESTIMATED 30-60 min
#
# GO FILES.  Every live stage needs `--go-file F`: an existing, non-empty file the MASTER MIND writes with the PI's go for THIS step on Thor.  The kit never writes it, never reads
# a PI word out of it (existence is the gate), never mints, never fires.  `gate` also needs `--gate-go-file`.  `--dry-run` prints every command, takes no lock, runs no Python,
# touches nothing, needs no go file.
#
# INPUTS by environment (paths on Thor; their hashes are COMPUTED by r10rl_fill.py, never typed):
#   R10RL_IN_INIT R10RL_IN_POOL R10RL_IN_HOLD R10RL_IN_HUMAN R10RL_IN_ROW9 R10RL_IN_PROBE_TOKENS R10RL_IN_PROBE_CODE R10RL_IN_METRIC_CACHE R10RL_IN_PDM_CODE_DIR
#   (the row-9 knots are NOT an input: the row9knots stage makes them and fillsmoke / fillfinal take that file)
#   R10RL_BRIDGE_CONFIG (A1X-C's bridge config.json, as the stage-0 queue used)   R7CODE (the dir with gpu_lock.py)   PYTHON (default: the Thor training venv)
#
# ⛔ THOR GPU PROTOCOL (as r10s3_prelaunch.sh): /home/nvidia/refcv7_post/thor_gpu.lock (blocking, <= 2 h) AND an EMPTY `nvidia-smi --query-compute-apps` once it is held; held for the whole
# GPU span of the stage(s); released by the process's exit.  Verdicts are read from ARTIFACTS (record JSON, markers), never from $? and never through a pipe; every python child closes
# the lock fds (9, 200); no pgrep -f / pkill -f; markers are ZZ...ZZ.  This script deletes nothing and kills nothing.
set -u
DRY=0; if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
STAGE="${1:-}"; shift || true
export MSYS_NO_PATHCONV=1
_VENV_PY=/home/nvidia/venvs/tanitad-train/bin/python
PY="${PYTHON:-$( [ -x "$_VENV_PY" ] && echo "$_VENV_PY" || echo python3 )}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && { pwd -W 2>/dev/null || pwd; })"
LOCKF=/home/nvidia/refcv7_post/thor_gpu.lock
OUTROOT="${OUT_ROOT:-/home/nvidia/r8ns/nt}"
CODE=""; COMMIT=""; WORK=""; GO=""; GATEGO=""; CFG="${R10RL_BRIDGE_CONFIG:-}"; SUITEV=""; PICOST=""; IMPEV=""
while [ $# -gt 0 ]; do case "$1" in
  --code) CODE="$2"; shift 2;; --commit) COMMIT="$2"; shift 2;; --work) WORK="$2"; shift 2;; --go-file) GO="$2"; shift 2;;
  --gate-go-file) GATEGO="$2"; shift 2;; --config) CFG="$2"; shift 2;; --out-root) OUTROOT="$2"; shift 2;;
  --suite-verdict) SUITEV="$2"; shift 2;; --pi-cost-approval) PICOST="$2"; shift 2;; --import-evidence) IMPEV="$2"; shift 2;;   # gate only (MM 2026-12-16: profile r10rl needs G-SUITE, G-SUITE-PINNED, the PI cost decision)
  *) echo "REFUSED: unknown argument $1"; exit 2;; esac; done

say() { echo "[r10rl-prelaunch:$STAGE] $*"; }
die() { say "REFUSED: $*"; echo "ZZR10RLPRELAUNCH-REFUSEDZZ"; exit 10; }
pyval() { "$PY" -c "$1" "${@:2}" 9>&- 200>&- | tr -d '\r'; }                 # a value, never a status
recval() { pyval 'import json,sys; d=json.load(open(sys.argv[1])); [d := d[k] for k in sys.argv[2].split(".")]; print(d)' "$1" "$2"; }
need_file() { [ -s "$1" ] || die "missing or empty: $1 ($2)"; }
VALID="fill basedump row9knots fillsmoke ktrl smoke all fillfinal gate"
case " $VALID " in *" $STAGE "*) ;; *) echo "usage: r10rl_prelaunch.sh [--dry-run] {fill|basedump|row9knots|fillsmoke|ktrl|smoke|all|fillfinal|gate} --code DIR --commit SHA40 [--work DIR] [--go-file F] [--gate-go-file F] [--config CFG]"; exit 2;; esac
[ -n "$CODE" ] || die "--code DIR (the shipped launch tree) is required"
case "$COMMIT" in [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]) ;; *) die "--commit must be 40 lowercase hex";; esac
C12="${COMMIT:0:12}"
[ -n "$WORK" ] || WORK="$OUTROOT/r10rl_kit/$C12"
KIT="$HERE"                                       # r10rl_fill.py, r10rl_ktrl.py, r10rl_zero_smoke.py sit beside this script (or in $CODE/stack/scripts when shipped)
[ -f "$KIT/r10rl_fill.py" ] || KIT="$CODE/stack/scripts"
ARM="${R10RL_ARM:-nt-r10rl-s0}"                    # the arm picks its committed argv AND its gate profile together, so one never runs under the other's name
case "$ARM" in nt-r10rl-veto-s[0-9]) PROFILE=r10rl-veto;; nt-r10rl-s[0-9]) PROFILE=r10rl;; *) die "R10RL_ARM=$ARM is not an R10-RL arm";; esac
GITARGV="$CODE/stack/ops/runs.d/$ARM.argv.json"
SCRIPTS="$CODE/stack/scripts"
PRE="$WORK/fills_pre.json"; BASE="$WORK/base/probe_base.npz"; KNOTS="$WORK/row9/row9_knots.json"; K9REC="$WORK/row9/row9_knots_record.json"; SMARGV="$WORK/smoke/argv.smoke.json"; SMREC="$WORK/smoke/fills_smoke.json"
KTOK="$WORK/ktrl/ktrl_tokens.json"; KREC="$WORK/ktrl/ktrl_record.json"; K12="$WORK/smoke/k12_record.json"; SMRUN="$WORK/smoke_runs/$ARM"
FINAL="$WORK/final/$ARM.argv.json"; FREC="$WORK/final/fills_final.json"; GATE_OUT="$WORK/gate"
export PYTHONPATH="$CODE/stack:$SCRIPTS:$CODE/taniteval${PYTHONPATH:+:$PYTHONPATH}"

IN_ARGS=()                                        # NAME=PATH of every input the environment names
for pair in r10_rl_init:R10RL_IN_INIT r10_rl_pool:R10RL_IN_POOL r10_rl_hold:R10RL_IN_HOLD r10_rl_human:R10RL_IN_HUMAN r10_rl_row9:R10RL_IN_ROW9 \
            r10_rl_probe_tokens:R10RL_IN_PROBE_TOKENS r10_rl_probe_code:R10RL_IN_PROBE_CODE \
            r10_metric_cache:R10RL_IN_METRIC_CACHE r10_pdm_code_dir:R10RL_IN_PDM_CODE_DIR; do
  n="${pair%%:*}"; v="${pair##*:}"; [ -n "${!v:-}" ] && IN_ARGS+=(--input "$n=${!v}")
done
INIT="${R10RL_IN_INIT:-}"; PCODE="${R10RL_IN_PROBE_CODE:-}"

# ------------------------------------------------------------------------------------------------ guards and the GPU protocol
HAVE_LOCK=0; TOK=""
live_guard() {                                    # every live stage: a Master-Mind go file exists
  [ "$DRY" = 1 ] && return 0
  [ -n "$GO" ] && [ -s "$GO" ] || die "no --go-file (an existing non-empty file the Master Mind writes with the PI's go for this Thor step; this kit never writes it)"
}
gpu_take() {                                      # the protocol: a blocking lock, then an EMPTY GPU, then the bridge's gpu_lock token
  [ "$HAVE_LOCK" = 1 ] && return 0
  exec 9>"$LOCKF"; say "waiting for the Thor GPU lock (blocking, <= 2 h)"; flock -w 7200 9 || die "the Thor GPU lock stayed held for 2 h"
  NAPPS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')"
  [ "$NAPPS" = 0 ] || die "the GPU is not empty under the lock ($NAPPS compute app(s)): never share the GPU"
  HAVE_LOCK=1
  if [ -n "${R7CODE:-}" ] && [ -f "$R7CODE/gpu_lock.py" ]; then
    export R7_GPU_LOCK="$WORK/r10rl_gpu_token.lock"
    TOK="$("$PY" -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('r10rl-kit',0,log=lambda m:None) or 'NONE')" 9>&- 200>&- 2>/dev/null | tail -n 1)"
    [ -n "$TOK" ] && [ "$TOK" != NONE ] || die "gpu_lock.acquire gave no token (the bridge's cuda path refuses without one)"
    export R10RL_GPU_LOCK_TOKEN="$TOK"
    trap '"$PY" -c "import sys; sys.path.insert(0,\"$R7CODE\"); import gpu_lock; gpu_lock.release(\"$TOK\")" >/dev/null 2>&1 9>&- 200>&-' EXIT
  else die "R7CODE (the dir with gpu_lock.py) is not set: the bridge's cuda path needs the gpu_lock token"; fi
}
run() {                                           # run CMD...: dry = print; live = run with the lock fds closed, stdout/stderr to a log FILE named by $LOGF
  if [ "$DRY" = 1 ]; then say "DRY: $*"; return 0; fi
  mkdir -p "$(dirname "$LOGF")"; "$@" > "$LOGF" 2>&1 9>&- 200>&-; cat "$LOGF"
}
marker() { [ "$DRY" = 1 ] && return 0; grep -q "$1" "$LOGF" || die "the step did not print its marker $1 (see $LOGF)"; }

# ------------------------------------------------------------------------------------------------ the steps
st_fill() {
  live_guard
  [ "$DRY" = 1 ] || { need_file "$GITARGV" "the git argv of the launch tree"; mkdir -p "$WORK"; }
  LOGF="$WORK/log/fill_pre.log"
  run "$PY" "$KIT/r10rl_fill.py" --stage pre --git-argv "$GITARGV" --record "$PRE" "${IN_ARGS[@]}"; marker ZZR10RLFILL-OKZZ
}
st_basedump() {
  live_guard
  [ "$DRY" = 1 ] || { need_file "$PRE" "run the fill stage first"; gpu_take; }
  local tsha lpy
  if [ "$DRY" = 1 ]; then tsha="<sha256 of the probe token list, from $PRE>"; lpy="<--r10-label-python of the git argv>"
  else tsha="$(recval "$PRE" inputs.r10_rl_probe_tokens.hash)"; lpy="$(pyval 'import json,sys; a=json.load(open(sys.argv[1]))["argv"]; print(a[a.index("--r10-label-python")+1])' "$GITARGV")"; fi
  [ "$DRY" = 1 ] || { [ -n "$CFG" ] || die "--config / R10RL_BRIDGE_CONFIG (A1X-C's bridge config.json) is required"; [ ! -e "$BASE" ] || die "$BASE exists: a base dump is made once"; mkdir -p "$WORK/base"; }
  LOGF="$WORK/log/base_dump.log"
  run "$PY" "$SCRIPTS/r10rl_inrun_probe.py" base-dump --probe-code "$PCODE" --ckpt "$INIT" --config "${CFG:-<config>}" --tokens "${R10RL_IN_PROBE_TOKENS:-}" --tokens-sha256 "$tsha" \
      --out-npz "$BASE" --work-dir "$WORK/base/work" --label-backend pdm --label-workers 10 --label-python "$lpy" --pdm-code-dir "${R10RL_IN_PDM_CODE_DIR:-}" --metric-cache "${R10RL_IN_METRIC_CACHE:-}"
  marker ZZR10RL_BASE_DUMP; [ "$DRY" = 1 ] || need_file "$BASE" "the base dump npz"
}
st_row9knots() {
  live_guard
  [ "$DRY" = 1 ] || { need_file "$PRE" "run the fill stage first"; need_file "$BASE" "run basedump first (the row-9 knots follow the base dump)"; gpu_take; }
  local lpy
  if [ "$DRY" = 1 ]; then lpy="<--r10-label-python of the git argv>"
  else lpy="$(pyval 'import json,sys; a=json.load(open(sys.argv[1]))["argv"]; print(a[a.index("--r10-label-python")+1])' "$GITARGV")"; fi
  [ "$DRY" = 1 ] || { [ -n "$CFG" ] || die "--config / R10RL_BRIDGE_CONFIG (A1X-C's bridge config.json) is required"; [ ! -e "$KNOTS" ] || die "$KNOTS exists: the row-9 knots are made once"; mkdir -p "$WORK/row9"; }
  LOGF="$WORK/log/row9_knots.log"
  run "$PY" "$SCRIPTS/r10rl_row9_knots.py" run --probe-code "$PCODE" --ckpt "$INIT" --config "${CFG:-<config>}" --row9-list "${R10RL_IN_ROW9:-}" \
      --out-knots "$KNOTS" --out-record "$K9REC" --commit "$COMMIT" --work-dir "$WORK/row9/work" \
      --label-backend pdm --label-workers 10 --label-python "$lpy" --pdm-code-dir "${R10RL_IN_PDM_CODE_DIR:-}" --metric-cache "${R10RL_IN_METRIC_CACHE:-}"
  marker ZZR10RL_ROW9_KNOTS_OK; [ "$DRY" = 1 ] || need_file "$KNOTS" "the row-9 knots file"
}
st_fillsmoke() {
  live_guard
  [ "$DRY" = 1 ] || { need_file "$BASE" "run basedump first"; need_file "$KNOTS" "run row9knots first"; mkdir -p "$WORK/smoke"; }
  LOGF="$WORK/log/fill_smoke.log"
  run "$PY" "$KIT/r10rl_fill.py" --stage smoke --git-argv "$GITARGV" --record "$SMREC" --out "$SMARGV" --smoke-out "$SMRUN" "${IN_ARGS[@]}" --input "r10_rl_probe_base=$BASE" --input "r10_rl_row9_knots=$KNOTS"; marker ZZR10RLFILL-OKZZ
}
st_ktrl() {
  live_guard
  [ "$DRY" = 1 ] || { need_file "$SMARGV" "run fillsmoke first"; gpu_take; mkdir -p "$WORK/ktrl"; [ -n "$CFG" ] || die "--config / R10RL_BRIDGE_CONFIG is required"; }
  local psha inputs
  if [ "$DRY" = 1 ]; then psha="<sha256 of the pool list, from $PRE>"; inputs="<--inputs of $PCODE/probe_bridge.json>"
  else psha="$(recval "$PRE" inputs.r10_rl_pool.hash)"
    inputs="$(pyval 'import json,sys; a=json.load(open(sys.argv[1]+"/probe_bridge.json"))["argv"]; print(a[len(a)-1-a[::-1].index("--inputs")+1] if "--inputs" in a else "")' "$PCODE")"; fi
  LOGF="$WORK/log/ktrl_select.log"
  run "$PY" "$KIT/r10rl_ktrl.py" select --pool-file "${R10RL_IN_POOL:-}" --pool-sha256 "$psha" --restrict-to-inputs "$inputs" --out "$KTOK"
  [ "$DRY" = 1 ] || grep -q '^KTRL-TOKENS' "$LOGF" || die "token selection printed no KTRL-TOKENS line"
  LOGF="$WORK/log/ktrl_run.log"
  run "$PY" "$KIT/r10rl_ktrl.py" run --code "$CODE" --trainer-argv "$SMARGV" --probe-code "$PCODE" --ckpt "$INIT" --config "${CFG:-<config>}" --tokens "$KTOK" --out "$KREC"
  if [ "$DRY" != 1 ]; then grep -q 'ZZR10RL_KTRL_PASSZZ' "$LOGF" || die "KT-RL did not PASS (the record $KREC says why; a FAIL is a finding, not a retry)"; need_file "$KREC" "the KT-RL record"; fi
  say "KT-RL record sha256 (closes R10RL-KTRL): $( [ "$DRY" = 1 ] && echo '<computed live>' || sha256sum "$KREC" | cut -c1-64 )"
}
st_smoke() {
  live_guard
  [ "$DRY" = 1 ] || { need_file "$SMARGV" "run fillsmoke first"; need_file "$KREC" "KT-RL runs BEFORE the smoke (plan sec. 6 item 1)"; grep -q '"verdict": "PASS"' "$KREC" || die "$KREC is not a PASS"; gpu_take; }
  LOGF="$WORK/log/smoke.log"
  run "$PY" "$KIT/r10rl_zero_smoke.py" run --code "$CODE" --argv "$SMARGV" --init "$INIT" --out-record "$K12" --python "$PY" --timeout 7200
  if [ "$DRY" != 1 ]; then grep -q 'ZZR10RL_SMOKE_OKZZ' "$LOGF" || die "the zero-lr smoke is not OK (see $K12): the K1 / K2 literals are NOT set"; need_file "$K12" "the K12 record"; fi
  say "K12 literals: k1=$( [ "$DRY" = 1 ] && echo '<live>' || recval "$K12" halt_k1_literal ) k2=$( [ "$DRY" = 1 ] && echo '<live>' || recval "$K12" halt_k2_literal )"
  say "NEXT (the Master Mind, not this kit): write _R10RL_HALT and _R10RL_KTRL_SHA256 into launch_gate.py, re-run every test_launch_gate*.py, land, ship the tree, then run fillfinal + gate on the NEW commit"
}
st_fillfinal() {
  live_guard
  [ "$DRY" = 1 ] || { need_file "$K12" "the smoke's K12 record"; need_file "$KREC" "the KT-RL record"; need_file "$BASE" "the base dump"; need_file "$KNOTS" "the row-9 knots"; mkdir -p "$WORK/final"; }
  LOGF="$WORK/log/fill_final.log"
  run "$PY" "$KIT/r10rl_fill.py" --stage final --git-argv "$GITARGV" --record "$FREC" --out "$FINAL" --k12-record "$K12" --ktrl-record "$KREC" --launch-gate "$SCRIPTS/launch_gate.py" \
      "${IN_ARGS[@]}" --input "r10_rl_probe_base=$BASE" --input "r10_rl_row9_knots=$KNOTS"; marker ZZR10RLFILL-OKZZ
}
st_gate() {
  live_guard
  local EVO="$CODE/stack/ops/refcv8nt_eval_remap_thor.json"    # MM 2026-12-18: G-EVAL builds the eval model under the Thor file names; gate #1 on d3e50e9a FAILED G-EVAL without it (every other NT kit passes it)
  [ "$DRY" = 1 ] || { [ -n "$GATEGO" ] && [ -s "$GATEGO" ] || die "no --gate-go-file: the MINT needs the PI's go for the gate (this kit never writes it)"; need_file "$EVO" "the NT eval remap: G-EVAL cannot build the eval model without it"; [ -z "$IMPEV" ] || compgen -G "$IMPEV/G-*.json" > /dev/null || die "--import-evidence $IMPEV holds no G-*.json: name the evidence/ dir itself (the gate globs G-*.json directly in it; its parent reads INCOMPLETE, MM 2026-12-18)"; need_file "$FINAL" "run fillfinal first"; gpu_take; mkdir -p "$GATE_OUT"; }
  LOGF="$WORK/log/gate.log"
  local GX=(); [ -n "$SUITEV" ] && GX+=(--suite-verdict "$SUITEV"); [ -n "$PICOST" ] && GX+=(--pi-cost-approval "$PICOST"); [ -n "$IMPEV" ] && GX+=(--import-evidence "$IMPEV")
  run "$PY" "$SCRIPTS/launch_gate.py" run --profile "$PROFILE" --stage thor --tree "$CODE" --commit "$COMMIT" --argv-file "$FINAL" --out-dir "$GATE_OUT" --eval-kit /home/nvidia --eval-remap-overrides "$EVO" ${GX[@]+"${GX[@]}"}
  [ "$DRY" = 1 ] || { V="$(pyval 'import json,glob,sys; fs=sorted(glob.glob(sys.argv[1]+"/*_"+sys.argv[2]+".json")); d=json.load(open(fs[-1])) if fs else {}; print(d.get("verdict","NO-TOKEN"))' "$GATE_OUT" "$C12")"; say "gate verdict: $V"; [ "$V" = PASS ] || die "the gate verdict is '$V', not PASS (see $GATE_OUT)"; }
  say "STOP: a PASS token exists; the FIRE is the PI's and is not in this kit"
}

say "mode=$([ "$DRY" = 1 ] && echo dry-run || echo live) code=$CODE commit=$C12 work=$WORK"
case "$STAGE" in
  fill) st_fill;; basedump) st_basedump;; row9knots) st_row9knots;; fillsmoke) st_fillsmoke;; ktrl) st_ktrl;; smoke) st_smoke;;
  all) st_fill; st_basedump; st_row9knots; st_fillsmoke; st_ktrl; st_smoke; say "STOP after the smoke: the two pins are the Master Mind's (see NEXT above)";;
  fillfinal) st_fillfinal;; gate) st_gate;;
esac
echo "ZZR10RLPRELAUNCH-${STAGE}-DONEZZ"
