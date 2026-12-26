#!/bin/bash
# r10s3_wp10_chain.sh MODE -- MM ACTION on Thor (CPU only). MODE = DRY | RUN.
# Builds, the moment R10-WPS has FINISHED and no trainer runs:
#   (1) the strategic label store  tanitad.r10_str/1   (stack/scripts/build_r10_str_labels.py, WP4)  -> $OUT_DIR/$STR_NAME
#   (2) the R10-F const table      tanitad.r10_hier_const/1 (stack/scripts/build_r10_hier_const.py, WP3) -> $OUT_DIR/$CONST_NAME  (+ .md5)   [only when WITH_HIER=1]
# and a record JSON ($OUT_DIR/wp10_record.json) carrying every input md5, argv, duration and the tools commit. The two md5s are what launch_gate's
# `--r10-str-labels-md5` / `--r10-hier-const-md5` values (R10S3_L8_FLAGS / R10S3_CONST_FLAGS, launch_gate.py:1467-1468) bind.
# DRY: runs every refusal check, prints every command, builds nothing, writes nothing.   RUN: refusals, WAIT (bash loop, no Python), timing run, builds, md5, record.
# No Python runs before the wait ends (rule: no Python / RAM job on Thor while any trainer runs). Status lines: stdout, and (RUN) $OUT_DIR/wp10_chain.status.
# Markers: ZZWP10-DONE <str_md5> <const_md5|none> | ZZWP10-REFUSE_<why> | ZZWP10-STEP <name> | ZZWP10-DRY-END.   Progress lines never carry failure words.
#
# REQUIRED variables (no default; each is an MM decision or a Thor fact the SPEC does not fix -- see README "MM questions"):
#   TOOLS_TREE  the extracted tools tree (dir that holds stack/ and TREE_COMMIT.txt; from dev/ship_wp10.sh)
#   BLOBS       the shipped blob list for that tree (lines: <git blob sha1> <relpath>)
#   OUT_DIR     NEW output dir under /home/nvidia/r8ns/nt/labels/ (created by RUN; DRY needs only its parent)
#   STR_PYTHON  the navsim-cpu venv python (NAVSIM SceneLoader)
#   WITH_HIER   1 = also build the R10-F const table, 0 = strategic store only
#   (when WITH_HIER=1)  HIER_PYTHON (python with numpy + torch), AUX_NPZ (the `tanitad.r10_hier_aux/1` file; NO producer script exists in the repo, Q-D), V9_MD5
# Optional (defaults from source / MM facts):
#   LOGS_DIR=/home/nvidia/r8ns/navtrain/navsim_logs  TOKEN_TABLE=/home/nvidia/r8ns/nt/labels/a1/token_table_nt.json
#   V9_NPZ=/home/nvidia/r8ns/nt/labels/a1/v9_labels_nt_train.npz  S2_LABELS=/home/nvidia/r8ns/nt/labels/a1/s2_labels_nt_train.jsonl.gz (record only, no builder reads it)
#   WPS_RUN=/home/nvidia/r8ns/nt/runs/nt-r10wps-s0  STR_NAME=r10_str_navtrain_v1.zip  CONST_NAME=r10_hier_const.json (launch_gate.py:1595)
#   NOW_ROW=9 (refcv10_str.py:77)  LAT_VARIANT=a (refc_v3_train.py:14241; R10-WPS argv --r8-v9-lat-variant a)  WORKERS=6  ALLOW_FAILURES=0  TIMING_LIMIT=300
#   MAX_PROJECTED_S=21600  MIN_FREE_GB=5  WAIT_SEC=60  WAIT_MAX_SEC=43200  TRAINER_PATTERNS="refc_v3_train.py v8f_mini_train.py refcv8_train.py"  PROC_ROOT=/proc
set -u
MODE=${1:-}
case "$MODE" in DRY|RUN) ;; *) echo "ZZWP10-REFUSE_bad_mode '$MODE' (usage: r10s3_wp10_chain.sh DRY|RUN)"; exit 9;; esac
LOGS_DIR=${LOGS_DIR:-/home/nvidia/r8ns/navtrain/navsim_logs}
TOKEN_TABLE=${TOKEN_TABLE:-/home/nvidia/r8ns/nt/labels/a1/token_table_nt.json}
V9_NPZ=${V9_NPZ:-/home/nvidia/r8ns/nt/labels/a1/v9_labels_nt_train.npz}
S2_LABELS=${S2_LABELS:-/home/nvidia/r8ns/nt/labels/a1/s2_labels_nt_train.jsonl.gz}
WPS_RUN=${WPS_RUN:-/home/nvidia/r8ns/nt/runs/nt-r10wps-s0}
STR_NAME=${STR_NAME:-r10_str_navtrain_v1.zip}; CONST_NAME=${CONST_NAME:-r10_hier_const.json}
NOW_ROW=${NOW_ROW:-9}; LAT_VARIANT=${LAT_VARIANT:-a}; WORKERS=${WORKERS:-6}; ALLOW_FAILURES=${ALLOW_FAILURES:-0}; TIMING_LIMIT=${TIMING_LIMIT:-300}
MAX_PROJECTED_S=${MAX_PROJECTED_S:-21600}; MIN_FREE_GB=${MIN_FREE_GB:-5}; WAIT_SEC=${WAIT_SEC:-60}; WAIT_MAX_SEC=${WAIT_MAX_SEC:-43200}
TRAINER_PATTERNS=${TRAINER_PATTERNS:-"refc_v3_train.py v8f_mini_train.py refcv8_train.py"}; PROC_ROOT=${PROC_ROOT:-/proc}
export PYTHONDONTWRITEBYTECODE=1

STATUS=""
st() { echo "$*"; [ -n "$STATUS" ] && [ -d "$(dirname "$STATUS")" ] && echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; return 0; }
refuse() { st "ZZWP10-REFUSE_$1 ${2:-}"; exit "${3:-10}"; }
need() { eval "v=\${$1:-}"; [ -n "$v" ] || refuse "missing_var_$1" "(required variable, no default)" 9; }

for v in TOOLS_TREE BLOBS OUT_DIR STR_PYTHON WITH_HIER; do need $v; done
case "$WITH_HIER" in 0|1) ;; *) refuse bad_with_hier "'$WITH_HIER' (0 or 1)" 9;; esac
if [ "$WITH_HIER" = 1 ]; then for v in HIER_PYTHON AUX_NPZ V9_MD5; do need $v; done; fi
case "$WORKERS$TIMING_LIMIT$WAIT_SEC$MIN_FREE_GB" in *[!0-9]*) refuse bad_number "WORKERS/TIMING_LIMIT/WAIT_SEC/MIN_FREE_GB must be integers" 9;; esac
OUT_DIR=${OUT_DIR%/}
STR_OUT=$OUT_DIR/$STR_NAME; CONST_OUT=$OUT_DIR/$CONST_NAME; RECORD=$OUT_DIR/wp10_record.json
WORK=$OUT_DIR/.wp10_work.$$
[ "$MODE" = RUN ] && STATUS=$OUT_DIR/wp10_chain.status

# ---- (0) refusals -------------------------------------------------------------------------------------------------------------------------------- #
blob_sha() { { printf 'blob %s\0' "$(stat -c %s "$1")"; cat "$1"; } | sha1sum | cut -c1-40; }
verify_tree() {   # EVERY file in the blob list must exist with the listed blob sha, and the tree must hold no other file (pycache / TREE_COMMIT.txt aside)
  local bad=0 n=0 N sha rel got extra
  N=$(wc -l < "$BLOBS")
  while read -r sha rel; do
    [ -n "$rel" ] || continue
    if [ ! -f "$TOOLS_TREE/$rel" ]; then st "ZZWP10-REFUSE_tools_missing $rel"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; fi
    got=$(blob_sha "$TOOLS_TREE/$rel")
    if [ "$got" != "$sha" ]; then st "ZZWP10-REFUSE_tools_blob $rel want=$sha got=$got"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; fi
    n=$((n+1))
  done < "$BLOBS"
  [ $bad = 0 ] && [ $n = "$N" ] || return 1
  extra=$(find "$TOOLS_TREE" -type f ! -name TREE_COMMIT.txt ! -name '*.pyc' ! -path '*/__pycache__/*' | wc -l)
  [ "$extra" = "$N" ] || { st "ZZWP10-REFUSE_tools_extra_files found=$extra listed=$N"; return 1; }
  return 0
}
trainer_running() {   # prints the first matching pid; matches /proc/*/cmdline, never pgrep -f (self-match)
  local d pid c p
  for d in "$PROC_ROOT"/[0-9]*; do
    pid=${d##*/}; [ "$pid" = "$$" ] || [ "$pid" = "$PPID" ] && continue
    [ -r "$d/cmdline" ] || continue
    c=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null) || continue
    for p in $TRAINER_PATTERNS; do case "$c" in *"$p"*) echo "$pid"; return 0;; esac; done
  done
  return 1
}
wps_finished() { local m=$WPS_RUN/summary.json; [ -f "$m" ] && grep -q '"done"[[:space:]]*:[[:space:]]*true' "$m" 2>/dev/null && grep -q '"zerograd_gate"' "$m" 2>/dev/null; }
free_gb() { local d=$1; while [ ! -d "$d" ]; do d=$(dirname "$d"); done; df -Pk "$d" | awk 'NR==2{printf "%d", $4/1048576}'; }

[ -f "$BLOBS" ] && [ -s "$BLOBS" ] || refuse no_blob_list "$BLOBS"
[ -d "$TOOLS_TREE/stack/scripts" ] || refuse no_tools_tree "$TOOLS_TREE/stack/scripts"
[ -s "$TOOLS_TREE/TREE_COMMIT.txt" ] || refuse no_tree_commit "$TOOLS_TREE/TREE_COMMIT.txt"
TOOLS_COMMIT=$(head -c 40 "$TOOLS_TREE/TREE_COMMIT.txt")
verify_tree || refuse tools_not_verified "tree $TOOLS_TREE vs $BLOBS" 11
STR_PY=$TOOLS_TREE/stack/scripts/build_r10_str_labels.py; HIER_PY=$TOOLS_TREE/stack/scripts/build_r10_hier_const.py
[ -f "$STR_PY" ] || refuse no_builder "$STR_PY"
[ "$WITH_HIER" = 0 ] || [ -f "$HIER_PY" ] || refuse no_builder "$HIER_PY"
[ -x "$STR_PYTHON" ] || refuse no_python "$STR_PYTHON"
[ "$WITH_HIER" = 0 ] || [ -x "$HIER_PYTHON" ] || refuse no_python "$HIER_PYTHON"
for f in "$TOKEN_TABLE" "$V9_NPZ" "${V9_NPZ%.npz}.manifest.json" "$S2_LABELS"; do [ -s "$f" ] || refuse input_missing "$f"; done
[ -d "$LOGS_DIR" ] || refuse input_missing "$LOGS_DIR"
[ "$WITH_HIER" = 0 ] || [ -s "$AUX_NPZ" ] || refuse input_missing "$AUX_NPZ (the r10_hier_aux/1 file; no producer script exists in the repo)"
[ -d "$WPS_RUN" ] || refuse input_missing "$WPS_RUN (the R10-WPS run dir)"
for o in "$STR_OUT" "$STR_OUT.build.json" "$RECORD" ; do [ ! -e "$o" ] || refuse output_exists "$o (never overwritten; the MM decides)"; done
[ "$WITH_HIER" = 0 ] || for o in "$CONST_OUT" "$CONST_OUT.md5"; do [ ! -e "$o" ] || refuse output_exists "$o (never overwritten; the MM decides)"; done
FREE=$(free_gb "$OUT_DIR"); [ "${FREE:-0}" -ge "$MIN_FREE_GB" ] || refuse low_disk "free ${FREE:-?} GB < floor $MIN_FREE_GB GB on $OUT_DIR"
if [ "$WITH_HIER" = 1 ]; then got=$(md5sum "$V9_NPZ" | cut -c1-32); [ "$got" = "$V9_MD5" ] || refuse v9_md5 "file $got != V9_MD5 $V9_MD5"; fi
NROWS=$(grep -o '"clip_id"' "$TOKEN_TABLE" | wc -l)
[ "$NROWS" -gt 0 ] || refuse empty_token_table "$TOKEN_TABLE"
st "r10s3_wp10_chain mode=$MODE tools=$TOOLS_COMMIT rows=$NROWS out=$OUT_DIR with_hier=$WITH_HIER workers=$WORKERS free_gb=$FREE"

# ---- the commands (one definition, printed by DRY, run by RUN) ---------------------------------------------------------------------------------- #
env_common="PYTHONPATH=$TOOLS_TREE/stack PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1"
str_cmd() { echo "env $env_common OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 $STR_PYTHON $STR_PY --token-table $TOKEN_TABLE --logs-dir $LOGS_DIR --out $1 --now-row $NOW_ROW --workers $WORKERS --allow-failures $2${3:+ --limit $3}"; }
hier_cmd() { echo "env $env_common OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 $HIER_PYTHON $HIER_PY --out $1 --aux $AUX_NPZ --v9-release $V9_NPZ --v9-md5 $V9_MD5 --lat-variant $LAT_VARIANT"; }
if [ "$MODE" = DRY ]; then
  st "DRY_WAIT until $WPS_RUN/summary.json has done:true AND a zerograd_gate record, and no process cmdline under $PROC_ROOT matches: $TRAINER_PATTERNS (poll ${WAIT_SEC}s, max ${WAIT_MAX_SEC}s); re-checked before each build"
  st "DRY_NOW wps_finished=$(wps_finished && echo yes || echo no) trainer_pid=$(trainer_running || echo none)"
  st "DRY_CMD timing: $(str_cmd "$OUT_DIR/.wp10_work.<pid>/timing_store.zip" "$TIMING_LIMIT" "$TIMING_LIMIT")"
  st "DRY_CMD str   : $(str_cmd "$OUT_DIR/.wp10_work.<pid>/$STR_NAME" "$ALLOW_FAILURES")"
  [ "$WITH_HIER" = 1 ] && st "DRY_CMD hier  : $(hier_cmd "$OUT_DIR/.wp10_work.<pid>/$CONST_NAME")"
  st "DRY_PLAN: move the built files into $OUT_DIR with mv -n, write $RECORD, delete only the chain's own work dir by literal path"
  st "ZZWP10-DRY-END"; exit 0
fi

# ---- (1) WAIT ------------------------------------------------------------------------------------------------------------------------------------ #
mkdir -p "$OUT_DIR" || refuse mkdir "$OUT_DIR"
[ -n "$STATUS" ] && echo "$(date -u +%FT%TZ) r10s3_wp10_chain mode=$MODE tools=$TOOLS_COMMIT rows=$NROWS" >> "$STATUS"
wait_clear() {
  local t=0 pid
  while :; do
    if ! wps_finished; then st "ZZWP10-STEP wait_wps_run t=${t}s"
    elif pid=$(trainer_running); then st "ZZWP10-STEP wait_trainer_exit pid=$pid t=${t}s"
    else return 0; fi
    [ "$WAIT_MAX_SEC" -gt 0 ] && [ "$t" -ge "$WAIT_MAX_SEC" ] && return 1
    sleep "$WAIT_SEC"; t=$((t+WAIT_SEC))
  done
}
T_START=$(date +%s)
wait_clear || refuse wait_timeout "after ${WAIT_MAX_SEC}s" 12
st "ZZWP10-STEP wait_done waited=$(( $(date +%s) - T_START ))s"
verify_tree || refuse tools_not_verified "re-check after the wait" 11
mkdir "$WORK" || refuse mkdir "$WORK"
echo wp10 > "$WORK/.owner"
STEPS_J=""

# ---- (2) timing run, then the full strategic-label build ------------------------------------------------------------------------------------------ #
jnum() { grep -o "\"$1\": *-\?[0-9.]*" "$2" | head -1 | sed 's/.*: *//'; }
trainer_clear_or_refuse() { local p; if p=$(trainer_running); then refuse trainer_started "pid $p before $1" 13; fi; wps_finished || refuse wps_not_finished "before $1" 13; }
trainer_clear_or_refuse timing_run
st "ZZWP10-STEP timing_run limit=$TIMING_LIMIT"
TCMD=$(str_cmd "$WORK/timing_store.zip" "$TIMING_LIMIT" "$TIMING_LIMIT"); T0=$(date +%s)
( cd "$WORK" && eval "$TCMD" ) > "$WORK/timing.log" 2>&1; TRC=$?
T_TIM=$(( $(date +%s) - T0 ))
[ -s "$WORK/timing_store.zip.build.json" ] || refuse timing_no_output "rc=$TRC; see $WORK/timing.log (work dir kept)" 14
T_OK=$(jnum n_ok "$WORK/timing_store.zip.build.json"); T_UNBUILT=$(jnum n_failed "$WORK/timing_store.zip.build.json"); T_MASK=$(jnum n_masked "$WORK/timing_store.zip.build.json")
[ "$TIMING_LIMIT" -gt "$NROWS" ] && TL=$NROWS || TL=$TIMING_LIMIT
PROJ=$(( T_TIM * NROWS / TL ))
st "ZZWP10-STEP timing_done rows=$TL secs=$T_TIM rc=$TRC unbuilt=${T_UNBUILT:-?} masked=${T_MASK:-?} projected_full_s=$PROJ (ESTIMATED: first rows span few logs)"
[ "$PROJ" -le "$MAX_PROJECTED_S" ] || refuse projected_too_long "projected ${PROJ}s > ${MAX_PROJECTED_S}s (work dir kept)" 14

trainer_clear_or_refuse str_build
st "ZZWP10-STEP str_build rows=$NROWS"
SCMD=$(str_cmd "$WORK/$STR_NAME" "$ALLOW_FAILURES"); S0=$(date +%s)
( cd "$WORK" && eval "$SCMD" ) > "$WORK/str_build.log" 2>&1; SRC=$?
T_STR=$(( $(date +%s) - S0 ))
[ "$SRC" = 0 ] || refuse str_build_rc "rc=$SRC; see $WORK/str_build.log and $WORK/$STR_NAME.build.json (work dir kept)" 15
[ -s "$WORK/$STR_NAME" ] && [ -s "$WORK/$STR_NAME.build.json" ] || refuse str_no_output "$WORK/$STR_NAME" 15
S_OK=$(jnum n_ok "$WORK/$STR_NAME.build.json"); S_UNBUILT=$(jnum n_failed "$WORK/$STR_NAME.build.json"); S_MASK=$(jnum n_masked "$WORK/$STR_NAME.build.json"); S_SHORT=$(jnum masked_by_short_log "$WORK/$STR_NAME.build.json")
STR_MD5=$(md5sum "$WORK/$STR_NAME" | cut -c1-32)
st "ZZWP10-STEP str_done secs=$T_STR n_ok=${S_OK:-?} masked=${S_MASK:-?} masked_short_log=${S_SHORT:-?} unbuilt=${S_UNBUILT:-?} md5=$STR_MD5"

# ---- (3) hier-const ------------------------------------------------------------------------------------------------------------------------------- #
CONST_MD5=none; T_HIER=0; HCMD=""
if [ "$WITH_HIER" = 1 ]; then
  trainer_clear_or_refuse hier_build
  st "ZZWP10-STEP hier_build"
  HCMD=$(hier_cmd "$WORK/$CONST_NAME"); H0=$(date +%s)
  ( cd "$WORK" && eval "$HCMD" ) > "$WORK/hier_build.log" 2>&1; HRC=$?
  T_HIER=$(( $(date +%s) - H0 ))
  [ "$HRC" = 0 ] || refuse hier_build_rc "rc=$HRC; see $WORK/hier_build.log (work dir kept; the strategic store is built in $WORK)" 16
  [ -s "$WORK/$CONST_NAME" ] && [ -s "$WORK/$CONST_NAME.md5" ] || refuse hier_no_output "$WORK/$CONST_NAME" 16
  CONST_MD5=$(md5sum "$WORK/$CONST_NAME" | cut -c1-32)
  [ "$CONST_MD5" = "$(head -c 32 "$WORK/$CONST_NAME.md5")" ] || refuse hier_md5_mismatch "file $CONST_MD5 vs its .md5" 16
  st "ZZWP10-STEP hier_done secs=$T_HIER md5=$CONST_MD5"
fi

# ---- (4) install (never overwrite), md5, record --------------------------------------------------------------------------------------------------- #
for o in "$STR_OUT" "$STR_OUT.build.json" "$RECORD"; do [ ! -e "$o" ] || refuse output_exists "$o (appeared during the build; work dir kept)" 17; done
[ "$WITH_HIER" = 0 ] || for o in "$CONST_OUT" "$CONST_OUT.md5"; do [ ! -e "$o" ] || refuse output_exists "$o (appeared during the build; work dir kept)" 17; done
mv -n "$WORK/$STR_NAME" "$STR_OUT" && mv -n "$WORK/$STR_NAME.build.json" "$STR_OUT.build.json" || refuse install_str "mv" 17
[ "$(md5sum "$STR_OUT" | cut -c1-32)" = "$STR_MD5" ] || refuse install_str_md5 "$STR_OUT" 17
if [ "$WITH_HIER" = 1 ]; then
  mv -n "$WORK/$CONST_NAME" "$CONST_OUT" && mv -n "$WORK/$CONST_NAME.md5" "$CONST_OUT.md5" || refuse install_const "mv" 17
  [ "$(md5sum "$CONST_OUT" | cut -c1-32)" = "$CONST_MD5" ] || refuse install_const_md5 "$CONST_OUT" 17
fi
imd() { printf '{"path":"%s","bytes":%s,"md5":"%s"}' "$1" "$(stat -c %s "$1")" "$(md5sum "$1" | cut -c1-32)"; }
NLOGS=$(find "$LOGS_DIR" -maxdepth 1 -name '*.pkl' | wc -l)
{
  printf '{\n "schema":"tanitad.r10s3_wp10_record/1","written_utc":"%s","tools_commit":"%s","wps_run":"%s",\n' "$(date -u +%FT%TZ)" "$TOOLS_COMMIT" "$WPS_RUN"
  printf ' "wps_summary":%s,\n' "$(imd "$WPS_RUN/summary.json")"
  printf ' "inputs":{"token_table":%s,"v9_release":%s,"v9_manifest":%s,"s2_labels":%s,' "$(imd "$TOKEN_TABLE")" "$(imd "$V9_NPZ")" "$(imd "${V9_NPZ%.npz}.manifest.json")" "$(imd "$S2_LABELS")"
  [ "$WITH_HIER" = 1 ] && printf '"aux":%s,' "$(imd "$AUX_NPZ")"
  printf '"logs_dir":"%s","n_pkl":%s,"token_table_rows":%s},\n' "$LOGS_DIR" "$NLOGS" "$NROWS"
  printf ' "argv":{"timing":"%s","str":"%s","hier":"%s"},\n' "$TCMD" "$SCMD" "$HCMD"
  printf ' "durations_s":{"timing":%s,"str":%s,"hier":%s},"timing":{"rows":%s,"projected_full_s":%s},\n' "$T_TIM" "$T_STR" "$T_HIER" "$TL" "$PROJ"
  printf ' "str_build":{"n_ok":%s,"n_masked":%s,"masked_by_short_log":%s,"n_unbuilt":%s,"allowed":%s,"valid_fraction":"n_ok/(n_ok+n_masked), Q-W4-5: floor is the MM/WP9 call"},\n' "${S_OK:-null}" "${S_MASK:-null}" "${S_SHORT:-null}" "${S_UNBUILT:-null}" "$ALLOW_FAILURES"
  printf ' "outputs":{"str_store":%s,' "$(imd "$STR_OUT")"
  [ "$WITH_HIER" = 1 ] && printf '"hier_const":%s,' "$(imd "$CONST_OUT")"
  printf '"launch_values":{"_R10S3_STR_LABELS_MD5":"%s","_R10S3_HIER_CONST_MD5":"%s"}}\n}\n' "$STR_MD5" "$CONST_MD5"
} > "$RECORD"
st "ZZWP10-STEP record $RECORD"

# ---- cleanup of the chain's OWN work dir only (literal path, sentinel-checked, logged) -------------------------------------------------------------- #
if [ -f "$WORK/.owner" ] && [ "$WORK" = "$OUT_DIR/.wp10_work.$$" ]; then
  SZ=$(du -sk "$WORK" | cut -f1); rm -rf "${WORK:?}" && st "ZZWP10-STEP deleted_own_work_dir $WORK ${SZ}KB"
fi
st "ZZWP10-DONE str_md5=$STR_MD5 const_md5=$CONST_MD5 record=$RECORD"
