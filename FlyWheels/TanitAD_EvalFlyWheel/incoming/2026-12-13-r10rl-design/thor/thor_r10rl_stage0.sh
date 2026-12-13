#!/bin/bash
# thor_r10rl_stage0.sh [--dry] -- runs the R10-RL stage 0 probe on Thor, unattended, in the card's order, and stops at a failed control.
# Card: PREREG_R10RL_STAGE0.md (SEALED). Commands and paths: RUNBOOK_STAGE0.md. This script is the normal way to run it.
#
#   1 refuse unless: the go file is non-empty and no hold file exists; sha256sum -c of r10rl_in/SHA256SUMS and of r10rl_tree/TREE_SHA256SUMS passes; COMMIT.txt is the pinned commit;
#                    checkpoint and config sha256 equal the card's; free disk >= 5 GB
#   2 wait until the armed work is over: R10-BEV training and its supervisor, the three r10s3 chains, queue 1, queue 2.
#     S3 training running or armed => S3 has priority: write ZZR10RLQ_S3_PRIORITY and exit 0.
#   3 take Thor's GPU flock (re-exec under flock -o, as x2x3_gpu_protocol does) and the gpu_lock token; both released on every exit path
#   4 bank-check, 200 clips: above 0.5 s per clip => stop
#   5 run A seed 0 (pace guard 1.5 s/clip after >= 100 clips), control C1 (stop unless PASS), control C3 (not PASS => R1 has no verdict, go on)
#   6 run A seed 1, C1 with the two csv files swapped
#   7 run B: pool 5,000 -> 10,000 -> 20,000 into one --out (pace guard 0.4 s/clip)
#   8 the reader (--expect-hold 108), sha256 of every output, ZZR10RLQ_DONE with the reader's outcome row
# GPU part capped at 3 h in total over all attempts. Every step is resumable: a step is done only when its marker file exists,
# and that file is written only after the step's own marker / artifact was checked. A step's success is NEVER judged by an rc alone.
# Markers (one line each, in $STATUS): ZZR10RLQ_*   Per-step logs: $OUT/log/
#
#   live:  cd /home/nvidia/r8ns/nt; setsid nohup bash $THOR_KIT/thor_r10rl_stage0.sh > /home/nvidia/r8ns/podxfer/thor_r10rl.out 2>&1 < /dev/null &
#   dry:   bash thor_r10rl_stage0.sh --dry     (any time; needs no go file; writes and launches nothing; prints every command)
# This script never writes a go file, never deletes, and kills only the one probe process it started itself.
set -u
KITDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "${R10RLQ_ENV:-$KITDIR/thor_r10rl_env.sh}"
DRY=0
for a in "$@"; do case "$a" in --dry) DRY=1;; *) echo "ZZR10RLQ_REFUSE_usage thor_r10rl_stage0.sh [--dry]"; exit 9;; esac; done
STATE=$OUT/state; LOG=$OUT/log
UNDER=${R10RLQ_UNDER_LOCK:-0}
WOULD=0
CHILD=""; TOK=""; GPU_PREV=0; T_LOCK=0

# ------------------------------------------------------------------------------------------------------------ helpers
st() {   # one status line (live: appended to $STATUS and printed; dry: printed only)
  if [ $DRY = 1 ]; then echo "DRY_MARKER(not written): $*"; return 0; fi
  mkdir -p "$(dirname "$STATUS")" 2>/dev/null
  echo "$(date -u +%FT%TZ) $*" | tee -a "$STATUS"
}
refuse() {   # refuse <code> <detail> [rc]
  if [ $DRY = 1 ]; then echo "DRY_WOULD_REFUSE ZZR10RLQ_REFUSE_$1 $2"; WOULD=$((WOULD + 1)); return 0; fi
  st "ZZR10RLQ_REFUSE_$1 $2"; exit "${3:-10}"
}
stop_now() { st "ZZR10RLQ_STOP_$1 $2"; exit "${3:-20}"; }   # a stop after the lock is taken (never in dry)
is_done() { [ -e "$STATE/$1.done" ]; }
mark_done() { date -u +%FT%TZ > "$STATE/$1.done"; }
need() {   # need <path> [dir]: a non-empty file, or a directory
  if [ "${2:-f}" = d ]; then [ -d "$1" ] || refuse missing_input "dir $1" 10; else [ -s "$1" ] || refuse missing_input "$1" 10; fi
}
free_gb() { local kb; kb=$("$DF" -Pk "$1" 2>/dev/null | awk 'NR==2{print $4}'); case "$kb" in ''|*[!0-9]*) echo 0;; *) echo $((kb / 1048576));; esac; }
scan_all() {   # scan_all "<patterns>" -> "pid:pattern ..." ; matches the BASENAME of an argv token, never a substring, never this script, its parents, or the $( ) subshell that runs this scan (BASHPID: it has the script's own argv)
  local pats=$1 d pid tok p out=""
  for d in "$PROC_ROOT"/[0-9]*; do
    pid=${d##*/}; [ "$pid" = "$$" ] && continue; [ "$pid" = "$BASHPID" ] && continue; [ "$pid" = "$PPID" ] && continue; [ "$pid" = "${R10RLQ_OUTER_PID:-0}" ] && continue
    [ -r "$d/cmdline" ] || continue
    while IFS= read -r -d '' tok; do tok=${tok##*/}; for p in $pats; do [ "$tok" = "$p" ] && { out="$out $pid:$p"; break 2; }; done; done < "$d/cmdline"
  done
  echo "${out# }"
}
s3_state() {   # prints what says S3 training is running or armed (empty = none)
  local d pid tok b p hit="" hasT hasS f n
  for d in "$PROC_ROOT"/[0-9]*; do
    pid=${d##*/}; [ "$pid" = "$$" ] && continue; [ "$pid" = "$BASHPID" ] && continue; [ "$pid" = "$PPID" ] && continue; [ "$pid" = "${R10RLQ_OUTER_PID:-0}" ] && continue
    [ -r "$d/cmdline" ] || continue
    hasT=0; hasS=0
    while IFS= read -r -d '' tok; do
      case "$tok" in *"$S3_RUN_GLOB"*) hasS=1;; esac
      b=${tok##*/}
      for p in $PAT_TRAINER; do [ "$b" = "$p" ] && hasT=1; done
      for p in $PAT_S3; do [ "$b" = "$p" ] && hit="$hit $pid:$p"; done
    done < "$d/cmdline"
    [ $hasT = 1 ] && [ $hasS = 1 ] && hit="$hit $pid:s3_trainer"
  done
  for f in "$RUNS_D"/"$S3_RUN_GLOB"*.env; do   # armed: the launch wrote its manifest and the run is not finished
    [ -e "$f" ] || continue
    n=${f##*/}; n=${n%.env}
    grep -qE '"done": *true' "$RUNS/$n/summary.json" 2>/dev/null && continue
    hit="$hit env:$n"
  done
  echo "${hit# }"
}
busy_now() { scan_all "$PAT_TRAINER $PAT_CHAINS $PAT_Q1 $PAT_Q2"; }
marker_report() {   # information only: the end markers of the armed work
  local q1 q2 bev
  q1=$(tail -n 1 "$Q1_STATUS" 2>/dev/null | cut -c1-120); q2=$(grep -E '^ZZTHORQ2_STEP_END|^ZZREFUSE' "$Q2_OUT" 2>/dev/null | tail -n 1 | cut -c1-120)
  if grep -qE '"done": *true' "$BEV_SUMMARY" 2>/dev/null; then bev=done; else bev=not_done; fi
  echo "q1_last='$q1' q2_last_end='$q2' bev=$bev"
}

# ------------------------------------------------------------------------------------------------------------ step 1: refusals
preflight() {   # preflight full|quick   (quick skips the slow sha256 reads: the outer run already did them)
  local mode=$1 w gb
  if [ -s "$GO" ]; then [ $DRY = 1 ] && echo "INFO go file present: $GO"; else
    if [ $DRY = 1 ]; then echo "INFO go file absent ($GO): a live run refuses; --dry needs none"; else refuse no_go "$GO missing or empty (the MM writes it with the PI's words; this script never does)" 10; fi
  fi
  [ ! -e "$HOLD" ] || refuse hold "$HOLD exists: $(head -n 1 "$HOLD" 2>/dev/null | cut -c1-160)" 10
  need "$IN" d; need "$TREE" d
  if [ "$mode" = full ]; then
    if [ -s "$IN/SHA256SUMS" ]; then
      sumsout=$(cd "$IN" && sha256sum -c --quiet SHA256SUMS 2>&1); w=$?
      [ $w = 0 ] || refuse inputs_sha "sha256sum -c $IN/SHA256SUMS failed: $(printf '%s' "$sumsout" | head -n 3 | tr '\n' ';' | cut -c1-200)" 11
    else refuse inputs_sha "$IN/SHA256SUMS missing" 11; fi
  fi
  w=""; [ -s "$TREE/COMMIT.txt" ] && read -r w _ < "$TREE/COMMIT.txt"
  [ "$w" = "$COMMIT_PIN" ] || refuse commit "$TREE/COMMIT.txt is '$w', the card needs $COMMIT_PIN" 11
  if [ "$mode" = full ]; then
    if [ -s "$TREE/TREE_SHA256SUMS" ]; then
      sumsout=$(cd "$TREE" && sha256sum -c --quiet TREE_SHA256SUMS 2>&1); w=$?
      [ $w = 0 ] || refuse tree_sha "sha256sum -c $TREE/TREE_SHA256SUMS failed: $(printf '%s' "$sumsout" | head -n 3 | tr '\n' ';' | cut -c1-200)" 11
    else refuse tree_sha "$TREE/TREE_SHA256SUMS missing" 11; fi
    [ -s "$CK" ] && [ "$(sha256sum "$CK" | cut -c1-64)" = "$CK_SHA_PIN" ] || refuse ckpt_sha "$CK is not the card's checkpoint ($CK_SHA_PIN)" 11
    [ -s "$CFG" ] && [ "$(sha256sum "$CFG" | cut -c1-64)" = "$CFG_SHA_PIN" ] || refuse config_sha "$CFG is not the card's config ($CFG_SHA_PIN)" 11
  fi
  gb=$(free_gb "$NTD"); [ "$gb" -ge "$MIN_FREE_GB" ] || refuse disk "free $gb GB under $NTD, need >= $MIN_FREE_GB GB" 12
  # every path the commands use
  local f
  for f in "$P/r10rl_probe.py" "$P/r10rl_probe_read.py" "$P/r10rl_inputs.py" "$CK" "$CFG" "$SAMPLE" "$SAMPLE_INP" "$ROAD" "$IN/human/sample_human_knots.json" \
           "$IN/hold/RL_HOLD_LOGS.txt" "$IN/pool/POOL_TOKENS_5000.json" "$IN/pool/POOL_TOKENS_10000.json" "$IN/pool/POOL_TOKENS_20000.json" \
           "$IN/pool/pool_inputs_20000.json.gz" "$BANKED_S0" "$BANKED_S1" "$MANIFEST" "$RIGS" "$BRIDGE/refcv8_bridge.py" "$BRIDGE/run_bridge8.py" \
           "$BRIDGE/boot8.py" "$R7CODE/gpu_lock.py" "$R7CODE/run_bridge7.py" "$R10CODE/navsim_pdm_targets.py" "$BATT/r8_repoint.py" "$BATT/refcv8_eval_remap_devbox.json" \
           "$EVAL_KIT/data/anchors/refc_anchors_6s_v0cond_alat_117.pt" "$EVAL_KIT/data/refcv7/map_hires_class_weights_train_100x30.json" "$TREE/taniteval/taniteval/bench/navsim/bridge.py"; do need "$f"; done
  for f in "$SAMPLE_BANK" "$SAMPLE_LOGS" "$MCACHE_S" "$MCACHE_P" "$V2EP" "$TREE/taniteval" "$OVERLAY"; do need "$f" d; done
  [ -x "$PY" ] || refuse missing_input "python $PY" 10
  if [ -n "$LABEL_PYTHON" ]; then [ -x "$LABEL_PYTHON" ] || refuse missing_input "label python $LABEL_PYTHON" 10; [ -x "$NV_PY" ] || refuse missing_input "NAVSIM python $NV_PY" 10; fi
}

# ------------------------------------------------------------------------------------------------------------ the commands
# Each builder fills ARGS (the argv after the script path). Dry prints them; live runs the same arrays.
b_bankcheck() { ARGS=(bank-check --v2ep-dir "$V2EP" --manifest "$MANIFEST" --rigs "$RIGS" --tokens-file "$IN/pool/POOL_TOKENS_20000.json" --n 200); }
b_probe_sample() {   # b_probe_sample 0|1
  local arm=R8_LEGAL; [ "$1" = 1 ] && arm=R8_LEGAL_s1
  ARGS=(--bridge-code "$BRIDGE" --ckpt "$CK" --config "$CFG" --inputs "$SAMPLE_INP" --bank1 "$SAMPLE_BANK" --bank1-kind navtest --logs-root "$SAMPLE_LOGS"
        --road-plane "$ROAD" --tokens-file "$SAMPLE" --metric-cache "$MCACHE_S" --arm "$arm" --mode sample --chains on --doses D1,D2,D3
        --human-knots "$IN/human/sample_human_knots.json" --pdm-code-dir "$R10CODE")
  [ -n "$LABEL_PYTHON" ] && ARGS+=(--label-python "$LABEL_PYTHON")
  ARGS+=(--label-workers "$LABEL_WORKERS" --device cuda --gpu-lock-token "${TOK:-<TOKEN>}" --go-file "$GO" --out "$OUT/sample_s$1")
}
b_probe_pool() {   # b_probe_pool 5000|10000|20000
  ARGS=(--bridge-code "$BRIDGE" --ckpt "$CK" --config "$CFG" --inputs "$IN/pool/pool_inputs_20000.json.gz" --bank1 "$V2EP" --bank1-kind v2ep
        --v2ep-manifest "$MANIFEST" --v2ep-rigs "$RIGS" --logs-root "$SAMPLE_LOGS" --road-plane "$ROAD" --tokens-file "$IN/pool/POOL_TOKENS_$1.json"
        --metric-cache "$MCACHE_P" --arm R8_LEGAL --mode pool --chains off --hold-file "$IN/hold/RL_HOLD_LOGS.txt" --pdm-code-dir "$R10CODE")
  [ -n "$LABEL_PYTHON" ] && ARGS+=(--label-python "$LABEL_PYTHON")
  ARGS+=(--label-workers "$LABEL_WORKERS" --device cuda --gpu-lock-token "${TOK:-<TOKEN>}" --go-file "$GO" --out "$OUT/pool")
}
b_c1() {   # b_c1 0|1 : seed 0 files as named; seed 1 with the two csv files swapped
  if [ "$1" = 0 ]; then ARGS=(check-pick --dump "$OUT/sample_s0" --banked "$BANKED_S0" --banked-other-seed "$BANKED_S1")
  else ARGS=(check-pick --dump "$OUT/sample_s1" --banked "$BANKED_S1" --banked-other-seed "$BANKED_S0"); fi
}
b_c3() { ARGS=(check-human --dump "$OUT/sample_s0"); }
b_reader() { ARGS=(--sample-s0 "$OUT/sample_s0" --sample-s1 "$OUT/sample_s1" --pool "$OUT/pool" --hold-file "$IN/hold/RL_HOLD_LOGS.txt" --expect-hold "$EXPECT_HOLD" --taniteval-dir "$TREE/taniteval" --out "$OUT/read.json"); }
set_env() {
  export TANITAD_R10_EVAL_RANK=blended
  export R7_GPU_LOCK=$STATE/r10rl_gpu_token.lock                       # gpu_lock.py's own lock file: the token the probe checks with held_by
  unset REFCV6_KIT REFCV6_REMAP_OVERRIDES REFCV6_REPO REFCV7_KIT REFCV7_REMAP_OVERRIDES REFCV7_REPO R8_MUTATION R7_MUTATION REFCV10_LAB_MUTATE   # r8_repoint sets its own; an inherited one must not leak
  export TANITAD_REPO=$TREE R8_LAUNCH_TREE=$TREE R8_EVAL_KIT=$EVAL_KIT R8_BATTERY_CODE=$BATT                     # without these boot8.py falls back to a Windows path and refuses (found by the dev-box smoke, 2026-12-13)
  export PYTHONPATH=$TREE/stack:$TREE/taniteval:$R7CODE:$OVERLAY        # the probe; overlay_scipy stays LAST
  export R10RL_LABEL_PY=$NV_PY R10RL_LABEL_PP=$NV_PP:$TREE/taniteval     # the label workers, through thor_label_py.sh
  export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
}
print_plan() {
  echo "DRY_ENV TANITAD_R10_EVAL_RANK=blended R7_GPU_LOCK=$STATE/r10rl_gpu_token.lock TANITAD_REPO=$TREE R8_LAUNCH_TREE=$TREE R8_EVAL_KIT=$EVAL_KIT R8_BATTERY_CODE=$BATT PYTHONPATH=$TREE/stack:$TREE/taniteval:$R7CODE:$OVERLAY workers: $NV_PY PYTHONPATH=$NV_PP:$TREE/taniteval"
  echo "DRY_LOCK would run: $FLOCK -o -w $LOCK_WAIT_S -E 99 $GPU_LOCK bash $0 (re-exec), then gpu_lock.acquire('r10rl-stage0') -> token, released on every exit path"
  b_bankcheck;       echo "DRY_CMD: $PY $P/r10rl_inputs.py ${ARGS[*]}"
  b_probe_sample 0;  echo "DRY_CMD: $PY $P/r10rl_probe.py ${ARGS[*]}"
  b_c1 0;            echo "DRY_CMD: $PY $P/r10rl_inputs.py ${ARGS[*]}"
  b_c3;              echo "DRY_CMD: $PY $P/r10rl_inputs.py ${ARGS[*]}"
  b_probe_sample 1;  echo "DRY_CMD: $PY $P/r10rl_probe.py ${ARGS[*]}"
  b_c1 1;            echo "DRY_CMD: $PY $P/r10rl_inputs.py ${ARGS[*]}"
  local n; for n in 5000 10000 20000; do b_probe_pool $n; echo "DRY_CMD: $PY $P/r10rl_probe.py ${ARGS[*]}"; done
  b_reader;          echo "DRY_CMD: $PY $P/r10rl_probe_read.py ${ARGS[*]}"
  echo "DRY_CMD: (cd $OUT && find . -type f | sort | xargs sha256sum) > $OUT/SHA256SUMS_STAGE0.txt"
  echo "DRY_PACE sample ${PACE_SAMPLE_MAX} s/clip, pool ${PACE_POOL_MAX} s/clip after >= ${PACE_MIN_CLIPS} clips; bank-check max ${BANK_MAX} s/clip; GPU cap ${GPU_CAP_S} s"
}

# ------------------------------------------------------------------------------------------------------------ running pieces
gpu_used() { echo $(( GPU_PREV + $(date +%s) - T_LOCK )); }
stop_child() {   # only the PID this script started
  [ -n "$CHILD" ] || return 0
  if kill -0 "$CHILD" 2>/dev/null; then
    kill "$CHILD" 2>/dev/null
    local i; for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do kill -0 "$CHILD" 2>/dev/null || break; sleep 0.5; done
    kill -0 "$CHILD" 2>/dev/null && kill -9 "$CHILD" 2>/dev/null
  fi
  wait "$CHILD" 2>/dev/null
  CHILD=""
}
pace_over() {   # pace_over <log> <max> : 0 (true) when >= PACE_MIN_CLIPS new clips and the last s/token is above max; sets PACE_N PACE_V
  local k v
  k=$(grep -c '^ZZR10RL_PROGRESS ' "$1" 2>/dev/null); k=${k:-0}
  [ "$k" -gt 0 ] || return 1
  PACE_N=$((k * 25)); [ "$PACE_N" -ge "$PACE_MIN_CLIPS" ] || return 1
  v=$(grep '^ZZR10RL_PROGRESS ' "$1" | tail -n 1 | sed -n 's/.* \([0-9.][0-9.]*\) s\/token.*/\1/p')
  PACE_V=${v:-0}
  awk -v v="$PACE_V" -v m="$2" 'BEGIN{exit !(v+0 > m+0)}'
}
run_probe() {   # run_probe <tag> <pace_max> <arm> <mode> <outdir> <expect_n|0>   (ARGS holds the probe argv)
  local tag=$1 pace=$2 arm=$3 mode=$4 od=$5 expn=$6 att=1 L dl n_done n_meta rc why
  while [ -e "$LOG/${tag}_a${att}.log" ]; do att=$((att + 1)); done
  L=$LOG/${tag}_a${att}.log
  [ "$(gpu_used)" -lt "$GPU_CAP_S" ] || stop_now gpu_cap "GPU time used $(gpu_used) s, cap $GPU_CAP_S s; resumable" 22
  st "ZZR10RLQ_STEP_START $tag arm=$arm attempt=$att pace_max=$pace"
  "$PY" "$P/r10rl_probe.py" "${ARGS[@]}" > "$L" 2>&1 &
  CHILD=$!
  while kill -0 "$CHILD" 2>/dev/null; do
    sleep "$PACE_POLL_S"
    if pace_over "$L" "$pace"; then
      stop_child
      stop_now "pace_$tag" "s_per_token=$PACE_V after $PACE_N new clips, max $pace; the probe was stopped, parts kept; re-price (card sec. 8) before a rerun" 21
    fi
    if [ "$(gpu_used)" -ge "$GPU_CAP_S" ]; then
      stop_child
      stop_now gpu_cap "GPU time cap $GPU_CAP_S s reached in $tag; parts kept; resumable" 22
    fi
  done
  wait "$CHILD" 2>/dev/null; rc=$?; CHILD=""
  dl=$(grep -E "^ZZR10RL_DONE arm=$arm mode=$mode n=[0-9]+ " "$L" | tail -n 1)
  n_done=${dl#*" n="}; n_done=${n_done%% *}
  n_meta=$(sed -n 's/.*"n_tokens": *\([0-9][0-9]*\).*/\1/p' "$od/meta_$arm.json" 2>/dev/null | head -n 1)
  why=""
  [ -n "$dl" ] || why="no ZZR10RL_DONE line"
  [ -z "$why" ] && { [ -n "$n_meta" ] && [ "$n_done" = "$n_meta" ] || why="DONE n=$n_done but meta n_tokens=${n_meta:-none}"; }
  [ -z "$why" ] && { [ "$expn" = 0 ] || [ "$n_done" = "$expn" ] || why="n=$n_done, expected $expn"; }
  [ -z "$why" ] && { ls "$od"/part_*.npz > /dev/null 2>&1 || why="no part_*.npz in $od"; }
  [ -z "$why" ] && { ! grep -q 'ZZR10RL_PARITY_FAIL' "$L" || why="parity failed"; }
  if [ -n "$why" ]; then
    st "ZZR10RLQ_FAIL_$tag rc=$rc $why | $(grep -E 'ZZREFUSE|ZZR10RL_PARITY_FAIL|Error|error' "$L" | head -n 1 | cut -c1-200)"
    exit 30
  fi
  mark_done "$tag"; st "ZZR10RLQ_${tag}_DONE n=$n_done attempt=$att"
}
run_control() {   # run_control <logname> <marker> ; ARGS = r10rl_inputs.py argv. Sets CTRL_VERDICT from the marker line, never from the rc.
  local L=$LOG/$1.log line
  "$PY" "$P/r10rl_inputs.py" "${ARGS[@]}" > "$L" 2>&1
  line=$(grep "^$2 " "$L" | tail -n 1)
  CTRL_VERDICT=$(printf '%s' "$line" | sed -n 's/.*"verdict": *"\([^"]*\)".*/\1/p')
  [ -n "$CTRL_VERDICT" ] || CTRL_VERDICT=NONE
}
control_c1() {   # control_c1 0|1 ; stops everything unless PASS
  local s=$1
  if is_done "C1_s$s"; then return 0; fi
  b_c1 "$s"; run_control "C1_s$s" ZZR10RL_PICK_CONTROL
  if [ "$CTRL_VERDICT" != PASS ]; then stop_now "C1_s$s" "pick control verdict=$CTRL_VERDICT (not PASS): nothing further runs; build or backend defect, not a reading (card sec. 6)" 40; fi
  mark_done "C1_s$s"; st "ZZR10RLQ_C1_S${s}_PASS"
}

# ------------------------------------------------------------------------------------------------------------ main
if [ $DRY = 0 ]; then
  mkdir -p "$STATE" "$LOG" 2>/dev/null || { echo "ZZR10RLQ_REFUSE_no_out_dir $OUT"; exit 10; }
fi

if [ "$UNDER" != 1 ]; then
  # ---- outer part: step 1 refusals, step 2 wait, then step 3 lock -------------------------------------------------
  if [ $DRY = 0 ]; then
    dup=$(scan_all "thor_r10rl_stage0.sh"); [ -z "$dup" ] || { echo "ZZR10RLQ_REFUSE_already_running $dup"; exit 14; }
  fi
  st "ZZR10RLQ_START pid=$$ dry=$DRY commit=$COMMIT_PIN"
  preflight full
  s3=$(s3_state)
  if [ -n "$s3" ]; then
    if [ $DRY = 1 ]; then echo "DRY_S3 S3 training is running or armed ($s3): a live run would write ZZR10RLQ_S3_PRIORITY and exit 0"; else st "ZZR10RLQ_S3_PRIORITY $s3 (S3 has priority; this queue did not start; rerun it when S3 training is over)"; exit 0; fi
  fi
  busy=$(busy_now)
  if [ -n "$busy" ] && [ $DRY = 1 ]; then echo "DRY_WAIT armed work is alive: $busy -> a live run WAITS (poll ${POLL_S}s, max ${WAIT_MAX_S}s); $(marker_report)"
  elif [ $DRY = 0 ]; then
    t=0; last=""; settled=0
    while :; do
      s3=$(s3_state)
      if [ -n "$s3" ]; then st "ZZR10RLQ_S3_PRIORITY $s3 (S3 has priority; this queue did not start; rerun it when S3 training is over)"; exit 0; fi
      busy=$(busy_now)
      if [ -z "$busy" ]; then
        if [ "$settled" = 0 ] && [ "$SETTLE_S" != 0 ]; then settled=1; sleep "$SETTLE_S"; continue; fi
        break
      fi
      settled=0
      [ "$t" -lt "$WAIT_MAX_S" ] || { st "ZZR10RLQ_REFUSE_wait_timeout still alive after ${t}s: $busy"; exit 12; }
      [ "$busy" = "$last" ] || { st "ZZR10RLQ_WAIT t=${t}s alive=$busy $(marker_report)"; last=$busy; }
      sleep "$POLL_S"; t=$((t + POLL_S))
    done
    st "ZZR10RLQ_WAITED ${t}s $(marker_report)"
  fi
  if [ $DRY = 1 ]; then
    print_plan
    echo "ZZR10RLQ_DRY_END would_refuse=$WOULD"; exit 0
  fi
  # ---- step 3: the GPU flock. Re-exec under it (x2x3_gpu_protocol's way); the lock lives exactly as long as the inner script ----
  st "ZZR10RLQ_LOCK_WAIT $GPU_LOCK max ${LOCK_WAIT_S}s"
  R10RLQ_UNDER_LOCK=1 R10RLQ_OUTER_PID=$$ "$FLOCK" -o -w "$LOCK_WAIT_S" -E 99 "$GPU_LOCK" bash "$0" "$@"
  rc=$?
  if [ "$rc" = 99 ]; then st "ZZR10RLQ_REFUSE_lock_timeout $GPU_LOCK not free after ${LOCK_WAIT_S}s"; exit 14; fi
  exit "$rc"
fi

# ---- inner part: runs while the flock is held ------------------------------------------------------------------------------
T_START=$(date +%s)
on_exit() {
  local rc=$?
  stop_child
  if [ -n "$TOK" ]; then
    "$PY" -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" > /dev/null 2>&1
    st "ZZR10RLQ_TOKEN_RELEASED"
  fi
  if [ "$T_LOCK" != 0 ]; then echo $(( GPU_PREV + $(date +%s) - T_LOCK )) > "$STATE/gpu_seconds"; fi
  st "ZZR10RLQ_END rc=$rc"
}
trap on_exit EXIT
trap 'exit 143' TERM INT HUP
if "$FLOCK" -n "$GPU_LOCK" true 200>&- 2>/dev/null; then st "ZZR10RLQ_REFUSE_gpu_lock_not_held $GPU_LOCK"; exit 15; fi   # the pattern's own assertion: the lock must be held by the parent
st "ZZR10RLQ_LOCK_HELD $GPU_LOCK"
preflight quick
s3=$(s3_state); [ -z "$s3" ] || { st "ZZR10RLQ_S3_PRIORITY $s3 (found after the lock; nothing started)"; exit 0; }
busy=$(busy_now); [ -z "$busy" ] || { st "ZZR10RLQ_REFUSE_busy_after_lock $busy (never wait while holding the GPU lock)"; exit 14; }
gtry=0
while :; do
  nsout=$("$NVSMI" --query-compute-apps=pid --format=csv,noheader 2>/dev/null); nsrc=$?
  napps=$(printf '%s' "$nsout" | grep -c '[0-9]')
  { [ "$nsrc" = 0 ] && [ "${napps:-x}" = 0 ]; } && break
  gtry=$((gtry + 1)); [ "$gtry" -lt "$GPU_TRIES" ] || break
  st "ZZR10RLQ_GPU_RETRY $gtry of $GPU_TRIES: apps=${napps:-?} nvidia-smi rc=$nsrc"; sleep "$GPU_TRY_S"
done
{ [ "$nsrc" = 0 ] && [ "${napps:-x}" = 0 ]; } || { st "ZZR10RLQ_REFUSE_gpu_busy compute apps on the GPU: ${napps:-?} (nvidia-smi rc=$nsrc; a failed query is not a free GPU)"; exit 14; }
set_env
GPU_PREV=$(cat "$STATE/gpu_seconds" 2>/dev/null); case "$GPU_PREV" in ''|*[!0-9]*) GPU_PREV=0;; esac
T_LOCK=$(date +%s)
[ "$GPU_PREV" -lt "$GPU_CAP_S" ] || stop_now gpu_cap "GPU time already used: $GPU_PREV s of $GPU_CAP_S s" 22
TOK=$("$PY" -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('r10rl-stage0',0,log=lambda m:None) or 'NONE')" 2>> "$LOG/lock.err" | tail -n 1)
if [ -z "$TOK" ] || [ "$TOK" = NONE ]; then TOK=""; st "ZZR10RLQ_REFUSE_token (gpu_lock.acquire gave no token)"; exit 14; fi
st "ZZR10RLQ_TOKEN_TAKEN"

# ---- step 4: frame source check
if ! is_done bankcheck; then
  b_bankcheck; "$PY" "$P/r10rl_inputs.py" "${ARGS[@]}" > "$LOG/bankcheck.log" 2>&1
  bl=$(grep '^ZZR10RL_BANKCHECK ' "$LOG/bankcheck.log" | tail -n 1)
  [ -n "$bl" ] || stop_now bankcheck_no_marker "no ZZR10RL_BANKCHECK line: $(tail -n 2 "$LOG/bankcheck.log" | tr '\n' ';' | cut -c1-200)" 23
  bn=$(printf '%s' "$bl" | sed -n 's/.* n=\([0-9]*\).*/\1/p'); brate=$(printf '%s' "$bl" | sed -n 's/.*s_per_token=\([0-9.]*\).*/\1/p'); brig=$(printf '%s' "$bl" | sed -n 's/.*rigs=\([a-z]*\).*/\1/p')
  { [ "$bn" = 200 ] && [ -n "$brate" ] && [ "$brig" = yes ]; } || stop_now bankcheck_bad "marker is '$bl' (need n=200 and rigs=yes)" 23
  if awk -v v="$brate" -v m="$BANK_MAX" 'BEGIN{exit !(v+0 > m+0)}'; then stop_now bankcheck_slow "s_per_token=$brate, max $BANK_MAX: the pool frame source is too slow; re-price (RUNBOOK sec. 3 step 5)" 20; fi
  mark_done bankcheck; st "ZZR10RLQ_BANKCHECK_OK s_per_token=$brate"
fi

# ---- step 5: run A seed 0, C1, C3
if ! is_done A_s0; then b_probe_sample 0; run_probe A_s0 "$PACE_SAMPLE_MAX" R8_LEGAL sample "$OUT/sample_s0" "$EXPECT_SAMPLE"; fi
control_c1 0
if ! is_done C3; then
  b_c3; run_control C3 ZZR10RL_HUMAN_CONTROL
  echo "$CTRL_VERDICT" > "$STATE/c3.result"; mark_done C3
  if [ "$CTRL_VERDICT" = PASS ]; then st "ZZR10RLQ_C3_PASS"; else st "ZZR10RLQ_C3_NOT_PASS verdict=$CTRL_VERDICT R1_HAS_NO_VERDICT (card sec. 4 control 3); the queue goes on"; fi
fi

# ---- step 6: run A seed 1, C1 swapped
if ! is_done A_s1; then b_probe_sample 1; run_probe A_s1 "$PACE_SAMPLE_MAX" R8_LEGAL_s1 sample "$OUT/sample_s1" "$EXPECT_SAMPLE"; fi
control_c1 1

# ---- step 7: run B, three launches into one --out
for n in 5000 10000 20000; do
  if ! is_done "B_$n"; then b_probe_pool "$n"; run_probe "B_$n" "$PACE_POOL_MAX" R8_LEGAL pool "$OUT/pool" 0; fi
done

# ---- step 8: reader, sha256 of every output, DONE
if ! is_done READ; then
  b_reader; "$PY" "$P/r10rl_probe_read.py" "${ARGS[@]}" > "$LOG/read.log" 2>&1
  row=$(grep '^ZZR10RL_STAGE0 ' "$LOG/read.log" | tail -n 1)
  { [ -n "$row" ] && [ -s "$OUT/read.json" ]; } || { st "ZZR10RLQ_FAIL_READ no ZZR10RL_STAGE0 row or no read.json | $(grep -E 'ZZREFUSE|Error' "$LOG/read.log" | head -n 1 | cut -c1-200)"; exit 50; }
  printf '%s\n' "${row#ZZR10RL_STAGE0 }" > "$STATE/outcome_row.txt"
  mark_done READ; st "ZZR10RLQ_READ_DONE"
fi
if ! is_done SUMS; then
  rm -f "$OUT/SHA256SUMS_STAGE0.txt.tmp"
  (cd "$OUT" && LC_ALL=C find . -type f ! -name 'SHA256SUMS_STAGE0.txt*' ! -path './state/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS_STAGE0.txt.tmp)
  mv "$OUT/SHA256SUMS_STAGE0.txt.tmp" "$OUT/SHA256SUMS_STAGE0.txt"
  nfiles=$(cd "$OUT" && LC_ALL=C find . -type f ! -name 'SHA256SUMS_STAGE0.txt*' ! -path './state/*' | wc -l | tr -dc 0-9); nsums=$(wc -l < "$OUT/SHA256SUMS_STAGE0.txt" | tr -dc 0-9)
  { [ "$nfiles" = "$nsums" ] && [ "$nsums" -gt 0 ] && (cd "$OUT" && sha256sum -c --quiet SHA256SUMS_STAGE0.txt > /dev/null 2>&1); } || { st "ZZR10RLQ_FAIL_SUMS the sums file does not match the $nfiles output files ($nsums lines)"; exit 51; }
  mark_done SUMS; st "ZZR10RLQ_SUMS_DONE files=$(wc -l < "$OUT/SHA256SUMS_STAGE0.txt" | tr -dc 0-9) sha256=$(sha256sum "$OUT/SHA256SUMS_STAGE0.txt" | cut -c1-16)"
fi
c3=$(cat "$STATE/c3.result" 2>/dev/null); [ "$c3" = PASS ] || c3="NOT_PASS($c3)_R1_NO_VERDICT"
st "ZZR10RLQ_DONE c3=$c3 outcome=$(cat "$STATE/outcome_row.txt" 2>/dev/null)"
exit 0
