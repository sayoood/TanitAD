#!/bin/bash
# e3read_s6c_pull_score.sh [DRY] -- DEV-BOX half of the refcv9 E3 final read, in ONE command (MM wake at AWAIT_OFFTHOR).
# Modelled on k2dc02s1tail_s6c_pull_score.sh (+ _common.sh); NO comparator / K0-slot pulls (E3 needs none).  See README.md beside this file.
#
#   1 refuses (exit 5, ZZE3S6C-ABORT-NOAWAITZZ / -ROLLALIVEZZ) until Thor's $OUT/AWAIT_OFFTHOR exists AND the roll process is dead; refuses (6) on ROLL_ABORTED, an existing pull, low C: disk
#   2 exports stack/ + taniteval/ + the mapsel / l2 code dirs at the READ COMMIT (default 10f780de...) with `git -c core.autocrlf=false archive`, blob-verifies EVERY file
#   3 K-BASE inputs: registered sha + banked table + REDERIVED (all git blobs at the read commit), each sha-checked; REDERIVED also compared with Thor's copy; split sha-checked (Thor == repo == pin)
#   4 pulls (REAL only) read/ (whole), E3_{R9,R8}_mapsel/{trace_s0,trace_s1}.npz + rast_s0 + rast_s1, E3_R9_pf/s6_s0 + s6_s1, the run's summary.json: Thor-side sha256 list, tar over ssh, `sha256sum -c` + file count
#   5 sets every R9E3_* pin and runs stack/ops/r9e3_read/r9e3_s6c_resume.sh;  DRY runs it with R9E3_DRY=1 (it prints every command and touches nothing, so the pull dirs need not exist)
#
# MODE: (none)=REAL | DRY = every guard + code export + K-BASE/split checks + the resume script in R9E3_DRY=1; NO pull, NO python scoring.
# TEST ONLY: E3S6C_TEST_SKIP_AWAIT=1 skips ONLY the AWAIT_OFFTHOR / roll-pid checks, and only in DRY. REAL mode refuses it (exit 7).  In that test the Thor entries that do not exist yet are WARNed, not fatal.
# Overrides: E3S6C_D (work dir, default C:/Users/Admin/e3read_work)  E3S6C_COMMIT  E3S6C_ROLL_PID (default 104607)  E3S6C_THOR (ssh alias)  E3S6C_FLOOR_GB (default 6)
# EXIT: 0 PASS | 1 verdict not PASS | 2 resume: judge REFUSED | 3 resume abort | 4 resume refused to start | 5 NOT READY YET (no AWAIT_OFFTHOR / roll alive: just re-run later) | 6 refused / aborted here | 7 test env var used in REAL mode
# Markers (stdout, $D/logs/s6c.log, files in $D/markers): ZZE3S6C-DONEZZ rc N | ZZE3S6C-ABORT-<why>ZZ | ZZE3S6C-DRY-OKZZ
export PATH="/usr/bin:/bin:$PATH"
unset MSYS_NO_PATHCONV MSYS2_ARG_CONV_EXCL
MODE=${1:-}
D=${E3S6C_D:-/c/Users/Admin/e3read_work}
COMMIT=${E3S6C_COMMIT:-10f780de90ba}
ROLLPID=${E3S6C_ROLL_PID:-104607}
THOR=${E3S6C_THOR:-tanitad-thor-wifi}
FLOOR_MB=$(( ${E3S6C_FLOOR_GB:-6} * 1024 ))
GD=C:/Users/Admin/tanitad-push/.git
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
INC="FlyWheels/TanitAD_EvalFlyWheel/incoming"
E2P="TanitAD Research Lab/Architecture & Inference/Research/2026-10-27-perception-redesign"
OUT=/home/nvidia/r8ns/r9e3/runs/E3_READ
RUN9=/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02
SPLIT_THOR=/home/nvidia/r8ns/r9dump/DEV_HOLD_SPLIT.json
KB_THOR=/home/nvidia/r8ns/r9e3/e3read_inputs
SPLIT_SHA_PREFIX=ca5af020                      # the roll's pin (r9e3_read_env.thor.sh); the full sha is read from Thor and compared with the repo blob
KB_REG_PATH="$INC/2026-10-20-refcv8-perframe-final/raw/retime_trainfit_pf/FROZEN_GAINS_RETIME_train_pf.sha256"   # the registered sha, a git blob at the read commit (MM 12-04: same 64 hex 2aacc9ff... as qland/hold_r8pf/REGISTERED_PF_TABLE.sha256, which is not in git)
KB_BANKED_PATH="$INC/2026-10-20-refcv8-perframe-final/raw/retime_trainfit_pf/FROZEN_GAINS_RETIME_train_pf.json"
KB_REDER_PATH="$E2P/e3/refcv8_hold/kbase/FROZEN_GAINS_RETIME_train_pf.REDERIVED.json"
B_DUMP=C:/Users/Admin/refcv8_eval_archive/battery/step48852ema_pf
B_PLAN=C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out/arms/h2cn/H2CN_DEPLOY8
B_CODE=C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-15-refcv8-milestone-battery/code

mkdir -p "$D/logs" "$D/sha" "$D/markers" 2>/dev/null || { echo "ZZE3S6C-ABORT-MKDIRZZ cannot create $D"; exit 6; }
LOG=$D/logs/s6c.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
die() { local code=$1 why=$2; shift 2; say "ZZE3S6C-ABORT-${why}ZZ $*"; echo "$(date -u +%FT%TZ) $why exit $code $*" > "$D/markers/REFUSED_${MODE:-REAL}.txt"; exit "$code"; }
th() { timeout "${TH_TO:-120}" ssh -n -o ConnectTimeout=20 -o BatchMode=yes "$THOR" "$1" 2>/dev/null | tr -d '\r'; }
W2() { cygpath -m "$1"; }
say "START pid $$ mode ${MODE:-REAL} commit $COMMIT work $D"
[ -z "$MODE" ] || [ "$MODE" = DRY ] || die 6 USAGE "usage: e3read_s6c_pull_score.sh [DRY]"
if [ "${E3S6C_TEST_SKIP_AWAIT:-0}" = 1 ]; then
  [ "$MODE" = DRY ] || die 7 TESTSKIP-IN-REAL "E3S6C_TEST_SKIP_AWAIT=1 is a DRY-only test switch; REAL mode refuses it"
  say "WARNING: E3S6C_TEST_SKIP_AWAIT=1 (DRY test): the AWAIT_OFFTHOR and roll-pid guards are SKIPPED"
fi

# ---- 1 guards on Thor (read only) ----
[ "$(th "echo up")" = up ] || die 6 NOSSH "cannot reach $THOR"
[ "$(th "[ -e $OUT/ROLL_ABORTED ] && echo Y")" = Y ] && die 6 ROLLABORTED "$OUT/ROLL_ABORTED exists: $(th "head -c 200 $OUT/ROLL_ABORTED" | tr '\n' ' ')"
if [ "${E3S6C_TEST_SKIP_AWAIT:-0}" != 1 ]; then
  [ "$(th "[ -s $OUT/AWAIT_OFFTHOR ] && echo Y")" = Y ] || die 5 NOAWAIT "no $OUT/AWAIT_OFFTHOR (the Thor part is not done): $(th "tail -1 $OUT/ROLL_STATUS.txt" | cut -c1-200)"
  ARGS=$(th "ps -p $ROLLPID -o args=")
  case "$ARGS" in *r9e3_roll.sh*) die 5 ROLLALIVE "roll pid $ROLLPID is still alive: $(echo "$ARGS" | cut -c1-120)";; esac
  [ "$(th "tail -1 $OUT/ROLL_STATUS.txt | grep -c AWAIT-OFFTHOR")" = 1 ] || die 6 STATUS "last ROLL_STATUS line is not AWAIT-OFFTHOR: $(th "tail -1 $OUT/ROLL_STATUS.txt" | cut -c1-200)"
else
  say "TEST: Thor roll alive? $(th "ps -p $ROLLPID -o pid=,etime=" | tr -s ' ') ; AWAIT_OFFTHOR present? $(th "[ -e $OUT/AWAIT_OFFTHOR ] && echo Y || echo N")"
fi
th "grep -Eq '\"done\": *true' $RUN9/summary.json && grep -Eq '\"final_step\": *73280([^0-9]|\$)' $RUN9/summary.json && echo OK" | grep -q OK || die 6 NOSUMMARY "$RUN9/summary.json lacks done true / final_step 73280"
P=$D/pull; MS=$P/ms; RD=$P/read; R9PF=$P/E3_R9_pf
[ "$MODE" = DRY ] || { [ -e "$P" ] && die 6 EXISTS "$P exists (a previous pull or a half-made one): MM decision, delete by literal path then re-run"; }
PULLS="read $OUT|E3_R9_mapsel $OUT|E3_R8_mapsel $OUT|E3_R9_pf $OUT"
# Thor-side sizes (du -sm of exactly what is pulled) + the C: floor
SZ=0; MISSING=""
for e in "$OUT/read" "$OUT/E3_R9_pf/s6_s0" "$OUT/E3_R9_pf/s6_s1" "$OUT/E3_R9_mapsel/trace_s0.npz" "$OUT/E3_R9_mapsel/trace_s1.npz" "$OUT/E3_R9_mapsel/rast_s0" "$OUT/E3_R9_mapsel/rast_s1" \
         "$OUT/E3_R8_mapsel/trace_s0.npz" "$OUT/E3_R8_mapsel/trace_s1.npz" "$OUT/E3_R8_mapsel/rast_s0" "$OUT/E3_R8_mapsel/rast_s1" "$RUN9/summary.json"; do
  m=$(th "du -sm $e | cut -f1"); if [ -z "$m" ]; then MISSING="$MISSING $e"; else SZ=$((SZ + m)); fi
done
FREE=$(df -BM "$D" | awk 'NR==2 {gsub("M","",$4); print $4}')
if [ -n "$MISSING" ]; then
  [ "${E3S6C_TEST_SKIP_AWAIT:-0}" = 1 ] && say "TEST/DRY: not on Thor yet (WARN, fatal in a real run):$MISSING" || die 6 THORIN "missing on Thor:$MISSING"
fi
[ -n "$FREE" ] && [ "$FREE" -gt $((SZ + FLOOR_MB)) ] 2>/dev/null || die 6 CDISK "$D free ${FREE} MB; pull ${SZ} MB + ${FLOOR_MB} MB floor"
say "disk: pull ${SZ} MB (Thor du -sm of the existing entries), C: free ${FREE} MB, floor ${FLOOR_MB} MB -> ok"

# ---- dev-box pins that must already exist ----
for f in "$B_DUMP/s6_s0" "$B_DUMP/s6_s1" "$B_PLAN/DEPLOY8_POS_step48852ema_pf_s0.npz" "$B_PLAN/DEPLOY8_POS_step48852ema_pf_s1.npz" "$B_CODE" "$PY"; do
  [ -e "$f" ] || die 6 DEVPIN "dev-box pin target missing: $f"
done

# ---- 2 code export at the read commit, every file blob-verified ----
FULL=$(git --git-dir=$GD rev-parse "$COMMIT^{commit}" 2>/dev/null) || die 6 EXPORT "commit $COMMIT not in the mirror $GD"
C="$D/code_${FULL:0:12}"
paths=(stack taniteval "$INC/2026-10-25-refcv9-mapsel/code" "$INC/2026-10-25-refcv9-l2/code")
if [ ! -e "$C/.verified" ]; then
  [ -e "$C" ] && die 6 EXPORT "half-made export $C: MM deletes it by literal path"
  mkdir -p "$C" && git --git-dir=$GD -c core.autocrlf=false archive "$FULL" "${paths[@]}" | tar --force-local -x -C "$C" || die 6 EXPORT "git archive | tar failed"
  git --git-dir=$GD ls-tree -r "$FULL" -- "${paths[@]}" > "$D/sha/code_ls.tsv" || die 6 EXPORT "ls-tree"
  cut -f2- "$D/sha/code_ls.tsv" > "$D/sha/code_paths.txt"; awk -F'[ \t]' '{print $3}' "$D/sha/code_ls.tsv" > "$D/sha/code_want.txt"
  ( cd "$C" && git --git-dir=$GD hash-object --no-filters --stdin-paths < "$D/sha/code_paths.txt" ) > "$D/sha/code_got.txt" || die 6 EXPORT "hash-object"
  cmp -s "$D/sha/code_want.txt" "$D/sha/code_got.txt" || die 6 EXPORT "blob check failed: an exported file differs from the commit"
  echo "$FULL $(wc -l < "$D/sha/code_want.txt") files blob-verified" > "$C/.verified"
fi
[ -s "$C/stack/ops/r9e3_read/r9e3_s6c_resume.sh" ] && [ -s "$C/$INC/2026-10-25-refcv9-mapsel/code/mapsel_roll.py" ] || die 6 EXPORT "the export lacks the resume script or mapsel_roll.py"
say "code $C: $(cat "$C/.verified")"

# ---- 3 K-BASE inputs + split ----
KB=$D/kbase; mkdir -p "$KB"
git --git-dir=$GD cat-file blob "$FULL:$KB_BANKED_PATH" > "$KB/BANKED.json" && git --git-dir=$GD cat-file blob "$FULL:$KB_REDER_PATH" > "$KB/REDERIVED.json" || die 6 KBASE "cannot read the banked / rederived blobs at $COMMIT"
git --git-dir=$GD cat-file blob "$FULL:$KB_REG_PATH" > "$KB/REGISTERED_PF_TABLE.sha256" || die 6 KBASE "cannot read the registered sha blob at $COMMIT"
REGSHA=$(head -c 64 "$KB/REGISTERED_PF_TABLE.sha256")
echo "$REGSHA" | grep -Eq '^[0-9a-f]{64}$' || die 6 KBASE "registered sha blob does not start with 64 hex: $KB_REG_PATH"
[ "$(sha256sum "$KB/BANKED.json" | cut -d' ' -f1)" = "$REGSHA" ] || die 6 KBASE "sha256(banked table) != the registered sha $REGSHA"
RDSHA=$(sha256sum "$KB/REDERIVED.json" | cut -d' ' -f1)
[ "$(th "sha256sum $KB_THOR/REDERIVED.json" | cut -d' ' -f1)" = "$RDSHA" ] || die 6 KBASE "Thor's $KB_THOR/REDERIVED.json differs from the repo blob (sha $RDSHA)"
SPL=$D/inputs/DEV_HOLD_SPLIT.json; mkdir -p "$D/inputs"
th "cat $SPLIT_THOR" > "$SPL"; SPLSHA=$(sha256sum "$SPL" | cut -d' ' -f1)
[ "$SPLSHA" = "$(th "sha256sum $SPLIT_THOR" | cut -d' ' -f1)" ] && [ "${SPLSHA:0:8}" = "$SPLIT_SHA_PREFIX" ] || die 6 SPLIT "split copy sha ${SPLSHA:0:12} is not the Thor file / not $SPLIT_SHA_PREFIX..."
[ "$SPLSHA" = "$(git --git-dir=$GD cat-file blob "$FULL:$E2P/e0/DEV_HOLD_SPLIT.json" | sha256sum | cut -d' ' -f1)" ] || die 6 SPLIT "Thor's split != the repo's e0/DEV_HOLD_SPLIT.json at $COMMIT"
say "K-BASE: registered ${REGSHA:0:12} == banked; rederived ${RDSHA:0:12} == Thor's copy; split $SPLSHA (Thor == repo)"

# ---- the pins ----
export R9E3_RD="$(W2 "$RD")" R9E3_MS_ROOT="$(W2 "$MS")" R9E3_SPLIT="$(W2 "$SPL")" R9E3_TREE="$(W2 "$C")"
export R9E3_MAPSEL_CODE="$(W2 "$C/$INC/2026-10-25-refcv9-mapsel/code")" R9E3_L2_CODE="$(W2 "$C/$INC/2026-10-25-refcv9-l2/code")"
export R9E3_RUN_SUMMARY="$(W2 "$P/run/summary.json")" R9E3_R9_S6_ROOT="$(W2 "$R9PF")"
export R9E3_W12_B_DUMP_ROOT="$B_DUMP" R9E3_W12_B_PLAN_DIR="$B_PLAN" R9E3_BATTERY_CODE="$B_CODE"
export R9E3_KBASE_REG="$(W2 "$KB/REGISTERED_PF_TABLE.sha256")" R9E3_KBASE_BANKED="$(W2 "$KB/BANKED.json")" R9E3_KBASE_REDERIVED="$(W2 "$KB/REDERIVED.json")"
export R9E3_PY="$PY" PYTHONIOENCODING=utf-8
{ echo "# pins $(date -u +%FT%TZ)"; env | grep '^R9E3_' | sort; } > "$D/pins.env"

if [ "$MODE" = DRY ]; then
  say "DRY: guards pass, code exported, K-BASE/split verified; running the resume with R9E3_DRY=1 (prints, touches nothing; the pull dirs need not exist)"
  R9E3_DRY=1 bash "$C/stack/ops/r9e3_read/r9e3_s6c_resume.sh" > "$D/logs/resume_dry.log" 2>&1 < /dev/null; RC=$?
  say "resume DRY rc $RC, $(wc -l < "$D/logs/resume_dry.log") lines, $(grep -c '^\[dry\]' "$D/logs/resume_dry.log") [dry] commands, last: $(tail -1 "$D/logs/resume_dry.log" | cut -c1-120)"
  [ "$RC" = 0 ] && grep -q 'DRY-DONE' "$D/logs/resume_dry.log" || die 6 RESUME-DRY "resume script in R9E3_DRY=1 rc $RC (see $D/logs/resume_dry.log)"
  say "ZZE3S6C-DRY-OKZZ"; echo "$(date -u +%FT%TZ) DRY-OK" > "$D/markers/DRY_OK.txt"; exit 0
fi

# ---- 4 REAL: pull, each file sha256-verified against a Thor-side list ----
gate() { local k=0 CF; while :; do CF=$(powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB)" 2>/dev/null | tr -d '\r '); [ -n "$CF" ] && [ "$CF" -ge 5632 ] 2>/dev/null && { say "commit free $CF MB >= 5632"; return 0; }; k=$((k+1)); [ $k -ge 96 ] && return 1; sleep 300; done; }
mkdir -p "$RD" "$MS/E3_R9_mapsel" "$MS/E3_R8_mapsel" "$R9PF" "$P/run" || die 6 MKDIR "$P"
say "pulling ~${SZ} MB (C: free ${FREE} MB)"
pull() {   # pull TAG SRC DST entries...
  local tag=$1 src=$2 dst=$3; shift 3
  TH_TO=3600 th "cd $src && find $* -type f -print0 | sort -z | xargs -0 sha256sum" > "$D/sha/thor_$tag.sha256"
  [ -s "$D/sha/thor_$tag.sha256" ] || die 6 THORSHA "no sha256 list for $tag"
  timeout 3600 ssh -n -o ConnectTimeout=20 "$THOR" "cd $src && tar -cf - $*" | tar --force-local -xf - -C "$dst" || die 6 PULL "tar stream failed ($tag)"
  (cd "$dst" && sha256sum -c --quiet "$D/sha/thor_$tag.sha256") > "$D/sha/check_$tag.txt" 2>&1 || die 6 PULLSHA "$tag sha256 mismatch: $(head -3 "$D/sha/check_$tag.txt" | tr '\n' ' ')"
  local nx; nx=$(cd "$dst" && find "$@" -type f | wc -l)
  [ "$nx" = "$(wc -l < "$D/sha/thor_$tag.sha256")" ] || die 6 PULLCOUNT "$tag: $nx files on disk vs $(wc -l < "$D/sha/thor_$tag.sha256") listed"
  say "pulled $tag: $nx files sha256-equal to Thor"
}
pull read "$OUT" "$P" read
pull mapsel_r9 "$OUT/E3_R9_mapsel" "$MS/E3_R9_mapsel" trace_s0.npz trace_s1.npz rast_s0 rast_s1
pull mapsel_r8 "$OUT/E3_R8_mapsel" "$MS/E3_R8_mapsel" trace_s0.npz trace_s1.npz rast_s0 rast_s1
pull r9pf_s6 "$OUT/E3_R9_pf" "$R9PF" s6_s0 s6_s1
pull summary "$RUN9" "$P/run" summary.json

# ---- 5 the resume ----
gate || die 6 COMMITLOW "commit free < 5632 MB for 8 h; the pull is kept, re-run needs the pull dir moved by the MM"
say "running r9e3_s6c_resume.sh (pins in $D/pins.env)"
bash "$C/stack/ops/r9e3_read/r9e3_s6c_resume.sh" > "$D/logs/s6c_resume.log" 2>&1 < /dev/null; RC=$?
tail -4 "$D/logs/s6c_resume.log" | cut -c1-240 | tee -a "$LOG"
for f in E3_VERDICT.json E3_VERDICT.md INPUTS.json; do [ -s "$RD/$f" ] && say "output $RD/$f sha256 $(sha256sum "$RD/$f" | cut -c1-16)"; done
case "$RC" in 0|1) say "ZZE3S6C-DONEZZ rc $RC (0 PASS / 1 verdict not PASS) log $D/logs/s6c_resume.log"; echo "rc=$RC $(date -u +%FT%TZ)" > "$D/markers/DONE.txt"; exit "$RC";;
  *) say "ZZE3S6C-ABORT-RESUMEZZ rc $RC (2 judge REFUSED / 3 abort / 4 refused) log $D/logs/s6c_resume.log"; echo "resume rc=$RC $(date -u +%FT%TZ)" > "$D/markers/DONE.txt"; exit "$RC";; esac
