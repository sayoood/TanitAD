#!/bin/bash
# r10s3_hier_aux_chain.sh MODE -- MM ACTION on Thor (CPU only). MODE = DRY | RUN.   (R10S3-HIER-AUX, WP16; modelled on r10s3_wp10_chain.sh)
# Builds, once the WP10 chain has finished (ZZWP10-DONE in its status file) and no trainer runs:
#   (1) the R10-F aux file   tanitad.r10_hier_aux/1  (stack/scripts/build_r10_hier_aux.py)   -> $OUT_DIR/$AUX_NAME (+ .md5, .provenance.json)
#   (2) the R10-F const table tanitad.r10_hier_const/1 (stack/scripts/build_r10_hier_const.py --aux (1))  -> $OUT_DIR/$CONST_NAME (+ .md5)
# and a record JSON ($OUT_DIR/hier_aux_record.json) with every input md5, argv, duration and the tools commit. `launch_values._R10S3_HIER_CONST_MD5` is what launch_gate's
# `--r10-hier-const-md5` (R10S3_CONST_FLAGS, launch_gate.py:1468) binds. The producer reads POSES + ACTIONS only (the v2 manifest; no image is decoded), single process.
# DRY: runs every refusal check, prints every command, builds nothing, writes nothing.   RUN: refusals, WAIT (bash loop, no Python), timing run, builds, md5, record.
# No Python runs before the wait ends (rule: no Python / RAM job on Thor while any trainer runs). Status lines: stdout, and (RUN) $OUT_DIR/hier_aux_chain.status.
# Markers: ZZHIERAUX-DONE aux_md5=.. const_md5=.. | ZZHIERAUX-REFUSE_<why> | ZZHIERAUX-STEP <name> | ZZHIERAUX-DRY-END.   Progress lines never carry failure words.
#
# REQUIRED variables (no default): TOOLS_TREE (dir holding stack/ and TREE_COMMIT.txt, from dev/ship_wp10.sh at a commit that contains build_r10_hier_aux.py)
#   BLOBS (its blob list)   OUT_DIR (the WP10 out dir /home/nvidia/r8ns/nt/labels/r10_s3; created by RUN if absent)   PYTHON (Thor's /home/nvidia/venvs/tanitad-train/bin/python, 3.12)
#   V9_MD5 (65bf1f62461913d05732944d51ba13c2, MEASURED by the MM)
# Optional: V9_NPZ=/home/nvidia/r8ns/nt/labels/a1/v9_labels_nt_train.npz  V2_CACHE=/home/nvidia/r8ns/nt/v2ep_a1  CLIP_CLOCK=/home/nvidia/r8ns/nt/labels/a1/clip_clock_nt.jsonl
#   WP10_STATUS=$OUT_DIR/wp10_chain.status  AUX_NAME=r10_hier_aux.npz  CONST_NAME=r10_hier_const.json  LAT_VARIANT=a  WINDOW=8  MAX_HORIZON=20
#   TIMING_LIMIT=2000 (episodes)  MAX_PROJECTED_S=7200  MIN_FREE_GB=5  WAIT_SEC=60  WAIT_MAX_SEC=43200  ALLOW_MANIFEST_BUILD=0
#   TRAINER_PATTERNS="refc_v3_train.py v8f_mini_train.py refcv8_train.py"  PROC_ROOT=/proc
set -u
MODE=${1:-}
case "$MODE" in DRY|RUN) ;; *) echo "ZZHIERAUX-REFUSE_bad_mode '$MODE' (usage: r10s3_hier_aux_chain.sh DRY|RUN)"; exit 9;; esac
V9_NPZ=${V9_NPZ:-/home/nvidia/r8ns/nt/labels/a1/v9_labels_nt_train.npz}
V2_CACHE=${V2_CACHE:-/home/nvidia/r8ns/nt/v2ep_a1}
CLIP_CLOCK=${CLIP_CLOCK:-/home/nvidia/r8ns/nt/labels/a1/clip_clock_nt.jsonl}
AUX_NAME=${AUX_NAME:-r10_hier_aux.npz}; CONST_NAME=${CONST_NAME:-r10_hier_const.json}
LAT_VARIANT=${LAT_VARIANT:-a}; WINDOW=${WINDOW:-8}; MAX_HORIZON=${MAX_HORIZON:-20}; TIMING_LIMIT=${TIMING_LIMIT:-2000}
MAX_PROJECTED_S=${MAX_PROJECTED_S:-7200}; MIN_FREE_GB=${MIN_FREE_GB:-5}; WAIT_SEC=${WAIT_SEC:-60}; WAIT_MAX_SEC=${WAIT_MAX_SEC:-43200}
ALLOW_MANIFEST_BUILD=${ALLOW_MANIFEST_BUILD:-0}
TRAINER_PATTERNS=${TRAINER_PATTERNS:-"refc_v3_train.py v8f_mini_train.py refcv8_train.py"}; PROC_ROOT=${PROC_ROOT:-/proc}
export PYTHONDONTWRITEBYTECODE=1

STATUS=""
st() { echo "$*"; [ -n "$STATUS" ] && [ -d "$(dirname "$STATUS")" ] && echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; return 0; }
refuse() { st "ZZHIERAUX-REFUSE_$1 ${2:-}"; exit "${3:-10}"; }
need() { eval "v=\${$1:-}"; [ -n "$v" ] || refuse "missing_var_$1" "(required variable, no default)" 9; }

for v in TOOLS_TREE BLOBS OUT_DIR PYTHON V9_MD5; do need $v; done
case "$WINDOW$MAX_HORIZON$TIMING_LIMIT$WAIT_SEC$MIN_FREE_GB$ALLOW_MANIFEST_BUILD" in *[!0-9]*) refuse bad_number "WINDOW/MAX_HORIZON/TIMING_LIMIT/WAIT_SEC/MIN_FREE_GB/ALLOW_MANIFEST_BUILD must be integers" 9;; esac
OUT_DIR=${OUT_DIR%/}
WP10_STATUS=${WP10_STATUS:-$OUT_DIR/wp10_chain.status}
AUX_OUT=$OUT_DIR/$AUX_NAME; CONST_OUT=$OUT_DIR/$CONST_NAME; RECORD=$OUT_DIR/hier_aux_record.json
WORK=$OUT_DIR/.hieraux_work.$$
[ "$MODE" = RUN ] && STATUS=$OUT_DIR/hier_aux_chain.status

# ---- (0) refusals -------------------------------------------------------------------------------------------------------------------------------- #
blob_sha() { { printf 'blob %s\0' "$(stat -c %s "$1")"; cat "$1"; } | sha1sum | cut -c1-40; }
verify_tree() {   # EVERY file in the blob list must exist with the listed blob sha, and the tree must hold no other file (pycache / TREE_COMMIT.txt aside)
  local bad=0 n=0 N sha rel got extra
  N=$(wc -l < "$BLOBS")
  while read -r sha rel; do
    [ -n "$rel" ] || continue
    if [ ! -f "$TOOLS_TREE/$rel" ]; then st "ZZHIERAUX-REFUSE_tools_missing $rel"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; fi
    got=$(blob_sha "$TOOLS_TREE/$rel")
    if [ "$got" != "$sha" ]; then st "ZZHIERAUX-REFUSE_tools_blob $rel want=$sha got=$got"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; fi
    n=$((n+1))
  done < "$BLOBS"
  [ $bad = 0 ] && [ $n = "$N" ] || return 1
  extra=$(find "$TOOLS_TREE" -type f ! -name TREE_COMMIT.txt ! -name '*.pyc' ! -path '*/__pycache__/*' | wc -l)
  [ "$extra" = "$N" ] || { st "ZZHIERAUX-REFUSE_tools_extra_files found=$extra listed=$N"; return 1; }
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
wp10_done() { [ -f "$WP10_STATUS" ] && grep -q 'ZZWP10-DONE' "$WP10_STATUS" 2>/dev/null; }
free_gb() { local d=$1; while [ ! -d "$d" ]; do d=$(dirname "$d"); done; df -Pk "$d" | awk 'NR==2{printf "%d", $4/1048576}'; }

[ -f "$BLOBS" ] && [ -s "$BLOBS" ] || refuse no_blob_list "$BLOBS"
[ -d "$TOOLS_TREE/stack/scripts" ] || refuse no_tools_tree "$TOOLS_TREE/stack/scripts"
[ -s "$TOOLS_TREE/TREE_COMMIT.txt" ] || refuse no_tree_commit "$TOOLS_TREE/TREE_COMMIT.txt"
TOOLS_COMMIT=$(head -c 40 "$TOOLS_TREE/TREE_COMMIT.txt")
verify_tree || refuse tools_not_verified "tree $TOOLS_TREE vs $BLOBS" 11
AUX_PY=$TOOLS_TREE/stack/scripts/build_r10_hier_aux.py; HIER_PY=$TOOLS_TREE/stack/scripts/build_r10_hier_const.py
[ -f "$AUX_PY" ] || refuse no_builder "$AUX_PY"
[ -f "$HIER_PY" ] || refuse no_builder "$HIER_PY"
[ -x "$PYTHON" ] || refuse no_python "$PYTHON"
for f in "$V9_NPZ" "${V9_NPZ%.npz}.manifest.json" "$CLIP_CLOCK"; do [ -s "$f" ] || refuse input_missing "$f"; done
[ -d "$V2_CACHE" ] || refuse input_missing "$V2_CACHE"
[ -s "$V2_CACHE/_v2manifest.pt" ] || [ "$ALLOW_MANIFEST_BUILD" = 1 ] || refuse manifest_missing "$V2_CACHE/_v2manifest.pt (the producer would scan every clip and WRITE the sidecar into the cache dir; set ALLOW_MANIFEST_BUILD=1 to allow)"
for o in "$AUX_OUT" "$AUX_OUT.md5" "$AUX_OUT.provenance.json" "$CONST_OUT" "$CONST_OUT.md5" "$RECORD"; do [ ! -e "$o" ] || refuse output_exists "$o (never overwritten; the MM decides)"; done
FREE=$(free_gb "$OUT_DIR"); [ "${FREE:-0}" -ge "$MIN_FREE_GB" ] || refuse low_disk "free ${FREE:-?} GB < floor $MIN_FREE_GB GB on $OUT_DIR"
got=$(md5sum "$V9_NPZ" | cut -c1-32); [ "$got" = "$V9_MD5" ] || refuse v9_md5 "file $got != V9_MD5 $V9_MD5"
NFILES=$(find "$V2_CACHE" -maxdepth 1 -name '*.v2ep.pt' | wc -l)
[ "$NFILES" -gt 0 ] || refuse empty_v2_cache "$V2_CACHE"
st "r10s3_hier_aux_chain mode=$MODE tools=$TOOLS_COMMIT episodes=$NFILES out=$OUT_DIR free_gb=$FREE"

# ---- the commands (one definition, printed by DRY, run by RUN) ---------------------------------------------------------------------------------- #
env_common="PYTHONPATH=$TOOLS_TREE/stack PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2"
aux_cmd() { echo "env $env_common nice -n 10 $PYTHON $AUX_PY --out $1 --v9-release $V9_NPZ --v9-md5 $V9_MD5 --v2-cache $V2_CACHE --clip-clock-sidecar $CLIP_CLOCK --window $WINDOW --max-horizon $MAX_HORIZON --window-starts first${2:+ --limit $2}"; }
hier_cmd() { echo "env $env_common nice -n 10 $PYTHON $HIER_PY --out $1 --aux $2 --v9-release $V9_NPZ --v9-md5 $V9_MD5 --lat-variant $LAT_VARIANT"; }
if [ "$MODE" = DRY ]; then
  st "DRY_WAIT until $WP10_STATUS holds ZZWP10-DONE and no process cmdline under $PROC_ROOT matches: $TRAINER_PATTERNS (poll ${WAIT_SEC}s, max ${WAIT_MAX_SEC}s); re-checked before each build"
  st "DRY_NOW wp10_done=$(wp10_done && echo yes || echo no) trainer_pid=$(trainer_running || echo none)"
  st "DRY_CMD timing: $(aux_cmd "$OUT_DIR/.hieraux_work.<pid>/timing_aux.npz" "$TIMING_LIMIT")"
  st "DRY_CMD aux   : $(aux_cmd "$OUT_DIR/.hieraux_work.<pid>/$AUX_NAME")"
  st "DRY_CMD hier  : $(hier_cmd "$OUT_DIR/.hieraux_work.<pid>/$CONST_NAME" "$OUT_DIR/.hieraux_work.<pid>/$AUX_NAME")"
  st "DRY_PLAN: move the built files into $OUT_DIR with mv -n, write $RECORD, delete only the chain's own work dir by literal path"
  st "ZZHIERAUX-DRY-END"; exit 0
fi

# ---- (1) WAIT ------------------------------------------------------------------------------------------------------------------------------------ #
mkdir -p "$OUT_DIR" || refuse mkdir "$OUT_DIR"
[ -n "$STATUS" ] && echo "$(date -u +%FT%TZ) r10s3_hier_aux_chain mode=$MODE tools=$TOOLS_COMMIT episodes=$NFILES" >> "$STATUS"
wait_clear() {
  local t=0 pid
  while :; do
    if ! wp10_done; then st "ZZHIERAUX-STEP wait_wp10_chain t=${t}s"
    elif pid=$(trainer_running); then st "ZZHIERAUX-STEP wait_trainer_exit pid=$pid t=${t}s"
    else return 0; fi
    [ "$WAIT_MAX_SEC" -gt 0 ] && [ "$t" -ge "$WAIT_MAX_SEC" ] && return 1
    sleep "$WAIT_SEC"; t=$((t+WAIT_SEC))
  done
}
T_START=$(date +%s)
wait_clear || refuse wait_timeout "after ${WAIT_MAX_SEC}s" 12
st "ZZHIERAUX-STEP wait_done waited=$(( $(date +%s) - T_START ))s"
verify_tree || refuse tools_not_verified "re-check after the wait" 11
mkdir "$WORK" || refuse mkdir "$WORK"
echo hieraux > "$WORK/.owner"

# ---- (2) timing run, then the full producer ------------------------------------------------------------------------------------------------------ #
trainer_clear_or_refuse() { local p; if p=$(trainer_running); then refuse trainer_started "pid $p before $1" 13; fi; wp10_done || refuse wp10_not_done "before $1" 13; }
trainer_clear_or_refuse timing_run
st "ZZHIERAUX-STEP timing_run limit=$TIMING_LIMIT"
TCMD=$(aux_cmd "$WORK/timing_aux.npz" "$TIMING_LIMIT"); T0=$(date +%s)
( cd "$WORK" && eval "$TCMD" ) > "$WORK/timing.log" 2>&1; TRC=$?
T_TIM=$(( $(date +%s) - T0 ))
[ "$TRC" = 0 ] && [ -s "$WORK/timing_aux.npz" ] || refuse timing_failed "rc=$TRC; see $WORK/timing.log (work dir kept)" 14
[ "$TIMING_LIMIT" -gt "$NFILES" ] && TL=$NFILES || TL=$TIMING_LIMIT
PROJ=$(( T_TIM * NFILES / TL ))
st "ZZHIERAUX-STEP timing_done episodes=$TL secs=$T_TIM projected_full_s=$PROJ (ESTIMATED, start-up included per row: an upper bound)"
[ "$PROJ" -le "$MAX_PROJECTED_S" ] || refuse projected_too_long "projected ${PROJ}s > ${MAX_PROJECTED_S}s (work dir kept)" 14
rm -f "${WORK:?}/timing_aux.npz" "${WORK:?}/timing_aux.npz.md5" "${WORK:?}/timing_aux.npz.provenance.json"     # the timing run's own output, literal paths

trainer_clear_or_refuse aux_build
st "ZZHIERAUX-STEP aux_build episodes=$NFILES"
ACMD=$(aux_cmd "$WORK/$AUX_NAME"); A0=$(date +%s)
( cd "$WORK" && eval "$ACMD" ) > "$WORK/aux_build.log" 2>&1; ARC=$?
T_AUX=$(( $(date +%s) - A0 ))
[ "$ARC" = 0 ] || refuse aux_build_rc "rc=$ARC; see $WORK/aux_build.log (work dir kept)" 15
[ -s "$WORK/$AUX_NAME" ] && [ -s "$WORK/$AUX_NAME.md5" ] && [ -s "$WORK/$AUX_NAME.provenance.json" ] || refuse aux_no_output "$WORK/$AUX_NAME" 15
grep -q 'PARTIAL' "$WORK/aux_build.log" && refuse aux_partial "the full build reports a limited run" 15
AUX_MD5=$(md5sum "$WORK/$AUX_NAME" | cut -c1-32)
[ "$AUX_MD5" = "$(head -c 32 "$WORK/$AUX_NAME.md5")" ] || refuse aux_md5_mismatch "file $AUX_MD5 vs its .md5" 15
st "ZZHIERAUX-STEP aux_done secs=$T_AUX md5=$AUX_MD5"

# ---- (3) const table from it --------------------------------------------------------------------------------------------------------------------- #
trainer_clear_or_refuse hier_build
st "ZZHIERAUX-STEP hier_build"
HCMD=$(hier_cmd "$WORK/$CONST_NAME" "$WORK/$AUX_NAME"); H0=$(date +%s)
( cd "$WORK" && eval "$HCMD" ) > "$WORK/hier_build.log" 2>&1; HRC=$?
T_HIER=$(( $(date +%s) - H0 ))
[ "$HRC" = 0 ] || refuse hier_build_rc "rc=$HRC; see $WORK/hier_build.log (work dir kept; the aux file is built in $WORK)" 16
[ -s "$WORK/$CONST_NAME" ] && [ -s "$WORK/$CONST_NAME.md5" ] || refuse hier_no_output "$WORK/$CONST_NAME" 16
CONST_MD5=$(md5sum "$WORK/$CONST_NAME" | cut -c1-32)
[ "$CONST_MD5" = "$(head -c 32 "$WORK/$CONST_NAME.md5")" ] || refuse hier_md5_mismatch "file $CONST_MD5 vs its .md5" 16
st "ZZHIERAUX-STEP hier_done secs=$T_HIER md5=$CONST_MD5"

# ---- (4) install (never overwrite), md5, record --------------------------------------------------------------------------------------------------- #
for o in "$AUX_OUT" "$AUX_OUT.md5" "$AUX_OUT.provenance.json" "$CONST_OUT" "$CONST_OUT.md5" "$RECORD"; do [ ! -e "$o" ] || refuse output_exists "$o (appeared during the build; work dir kept)" 17; done
mv -n "$WORK/$AUX_NAME" "$AUX_OUT" && mv -n "$WORK/$AUX_NAME.md5" "$AUX_OUT.md5" && mv -n "$WORK/$AUX_NAME.provenance.json" "$AUX_OUT.provenance.json" || refuse install_aux "mv" 17
mv -n "$WORK/$CONST_NAME" "$CONST_OUT" && mv -n "$WORK/$CONST_NAME.md5" "$CONST_OUT.md5" || refuse install_const "mv" 17
[ "$(md5sum "$AUX_OUT" | cut -c1-32)" = "$AUX_MD5" ] || refuse install_aux_md5 "$AUX_OUT" 17
[ "$(md5sum "$CONST_OUT" | cut -c1-32)" = "$CONST_MD5" ] || refuse install_const_md5 "$CONST_OUT" 17
imd() { printf '{"path":"%s","bytes":%s,"md5":"%s"}' "$1" "$(stat -c %s "$1")" "$(md5sum "$1" | cut -c1-32)"; }
{
  printf '{\n "schema":"tanitad.r10s3_hier_aux_record/1","written_utc":"%s","tools_commit":"%s","wp10_status":"%s",\n' "$(date -u +%FT%TZ)" "$TOOLS_COMMIT" "$WP10_STATUS"
  printf ' "inputs":{"v9_release":%s,"v9_manifest":%s,"clip_clock":%s,"v2_cache":"%s","n_v2ep":%s,"v2_manifest_present":"%s"},\n' "$(imd "$V9_NPZ")" "$(imd "${V9_NPZ%.npz}.manifest.json")" "$(imd "$CLIP_CLOCK")" "$V2_CACHE" "$NFILES" "$([ -s "$V2_CACHE/_v2manifest.pt" ] && echo yes || echo no)"
  printf ' "argv":{"timing":"%s","aux":"%s","hier":"%s"},\n' "$TCMD" "$ACMD" "$HCMD"
  printf ' "durations_s":{"timing":%s,"aux":%s,"hier":%s},"timing":{"episodes":%s,"projected_full_s":%s},\n' "$T_TIM" "$T_AUX" "$T_HIER" "$TL" "$PROJ"
  printf ' "outputs":{"aux":%s,"hier_const":%s,"launch_values":{"_R10S3_HIER_CONST_MD5":"%s"}}\n}\n' "$(imd "$AUX_OUT")" "$(imd "$CONST_OUT")" "$CONST_MD5"
} > "$RECORD"
st "ZZHIERAUX-STEP record $RECORD"

# ---- cleanup of the chain's OWN work dir only (literal path, sentinel-checked, logged) -------------------------------------------------------------- #
if [ -f "$WORK/.owner" ] && [ "$WORK" = "$OUT_DIR/.hieraux_work.$$" ]; then
  SZ=$(du -sk "$WORK" | cut -f1); rm -rf "${WORK:?}" && st "ZZHIERAUX-STEP deleted_own_work_dir $WORK ${SZ}KB"
fi
st "ZZHIERAUX-DONE aux_md5=$AUX_MD5 const_md5=$CONST_MD5 record=$RECORD"
