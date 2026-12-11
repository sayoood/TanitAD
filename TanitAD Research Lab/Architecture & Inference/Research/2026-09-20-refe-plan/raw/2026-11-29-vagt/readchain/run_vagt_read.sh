#!/bin/bash
# VAGT-TRK READ CHAIN (CPU only).  Marker-driven, resumable.  NOT launched by its author: the MM launches it (run_vagt_read.cmd, WMI detached, CREATE_NO_WINDOW).
#
#   PHASE 1  waits DUMP_HC40_ASM.DONE -> make-spec hc40 p1 -> bits hc40 (shards) -> calibrate -> CALIB.json + CALIB.sha256 -> CALIB.DONE (prints the sha)
#            then WAITS for the MM to write  $OUT/CALIB_REGISTERED  (content = exactly that sha256; a mismatch refuses, exit 6)
#   PHASE 2  needs CALIB_REGISTERED + DUMP_NT_ASM.DONE + DUMP_NT_DET.DONE -> make-spec navtest -> bits navtest -> controls
#            -> [hc40 phase-2 bits -> C-SHUF/C-SHIFT, P2_HC40=1] -> CTRL-DET bits -> external controls -> quality (soft) -> read -> picks_navtest.npz
# Every python step runs behind  cgate.py <FLOOR> <CGWAIT> -- commit_probe.py <probe.json> -- <cmd>.  One NAVSIM process at a time (shards run in sequence).
# Markers: $OUT/markers/<step>.DONE | <step>.FAILED (log tail) | CALIB.DONE | PHASE1.DONE | READ.DONE | ALL.DONE.  A re-run skips DONE steps; a FAILED marker must be inspected and deleted before relaunch.
# Exit codes: 0 done, 1 step failed, 3 a DUMP_*.FAILED seen, 5 preflight/precondition BLOCKER, 6 CALIB_REGISTERED mismatch, 7 CAL-NULL (navtest not allowed: a RESULT, not a failure), 9 read done but quality failed.
# FIXTURE=1: ONLY the inputs change (dumps, markers, token lists, out root -> readchain/work/fixture, loud --subset-ok/--allow-* flags, small control n); every line below runs as in a real launch.
set -u
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:$PATH"
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
ART=E:/Projects/TanitAD-artifacts
H=$ART/vagt/readchain
PYD=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe                    # cgate + probe (as the MM's cgate callers)
PYN=${PYN_OVERRIDE:-C:/Users/Admin/navsim-crun/venv/Scripts/python.exe}                      # the NAVSIM venv the driver's tests ran in (read/tests/test_navsim.py header)
CGATE=${CGATE_OVERRIDE:-$ART/mm/commitlog/cgate.py}       # *_OVERRIDE vars exist only for the stub LOGIC test (stub/); a real launch sets none
PROBE=$H/commit_probe.py
DRV=${DRV_OVERRIDE:-$ART/vagt/read/vagt_check_run.py}
EXTRAS=${EXTRAS_OVERRIDE:-$H/extras.py}
FIXSETUP=${FIXSETUP_OVERRIDE:-$H/fixture_setup.py}
FIXTURE=${FIXTURE:-0}
FLOOR=${CGATE_FLOOR:-5500}
FLOOR_BITS=${CGATE_FLOOR_BITS:-4000}   # MM 12-02: bits steps only. FIXTURE probe (work/fixture/run/read/probe/bits_*.json) MEASURED commit drop 443-768 MB, private peak <= 664 MB; controls 2,127 MB stays on FLOOR. Lets phase 1 overlap the VAGT navtest dump.
if [ "$FIXTURE" = 1 ]; then
  FX=${FIXTURE_DIR:-$H/work/fixture}; RUN=$FX/run; CGWAIT=${CGATE_WAIT:-3600}; POLL=2
  N_GT0=${N_GT0:-4}; N_NOMAP=${N_NOMAP:-4}; N_MONO=${N_MONO:-4}; DET_N=${DET_N:-4}
  BITS_HC_TOK=(--tokens-file "$FX/hc40_tokens.txt"); BITS_NT_TOK=(--tokens-file "$FX/navtest_tokens.txt")
  CAL_X=(--subset-ok); MS_NT_X=(--allow-fixture-calib); BITS_NT_ALLOW=(--allow-fixture-calib); READ_X=(--allow-subset)
else
  RUN=${VAGT_RUN:-F:/vagt_run}; CGWAIT=${CGATE_WAIT:-21600}; POLL=120
  N_GT0=${N_GT0:-300}; N_NOMAP=${N_NOMAP:-100}; N_MONO=${N_MONO:-3482}; DET_N=${DET_N:-100}      # card section 5: GT0 first 300 sorted navtest, NOMAP first 100 HC40, DET first 100 navtest; MONO (i) = card l.200 "on HC40, on every proposal" -> all 3,482 HC40 tokens (MM 12-02: a smaller n would narrow a registered control)
  BITS_HC_TOK=(); BITS_NT_TOK=(); CAL_X=(); MS_NT_X=(); BITS_NT_ALLOW=(); READ_X=()
fi
NSH_HC=${NSH_HC40:-3}; NSH_NT=${NSH_NT:-1}; P2_HC40=${P2_HC40:-1}
IM=$RUN/markers                      # the dump runner's markers (READ ONLY here)
DD=$RUN/dumps                        # $DD/{hc40,navtest,navtest_det}__{s0,s1,shuf}.npz
OUT=$RUN/read                        # STABLE output root
M=$OUT/markers; LG=$OUT/logs; PR=$OUT/probe; TMPD=$OUT/tmp
mkdir -p "$M" "$LG" "$PR" "$TMPD"
export TEMP="$TMPD" TMP="$TMPD" TMPDIR="$TMPD"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896;C:/Users/Admin/navsim-crun/nuplan-devkit"
# The HC40 metric caches: the driver's built-in root (F:/vdactrk_trk_hc40/g0mc/cache_rebuilt) is EMPTY for the card list; the rebuilt 3,482-token cache is here (driver supports VAGT_HC40_MC):
export VAGT_HC40_MC="F:/vagt_run/hc40_mc/cache"
say() { echo "[$(date -u +%FT%TZ)] READ $*" | tee -a "$OUT/READ_CHAIN.log"; }
fail() { echo "$1 $(date -u +%FT%TZ)" > "$M/$2.FAILED"; say "FAILED $2: $1"; exit "${3:-1}"; }
cg() {   # real launch: cgate rc 75 (floor not met within CGWAIT, nothing run) = wait again, never a step failure (MM 12-02); FIXTURE keeps rc 75 as a failure
  local n=$1 rc; shift
  while :; do
    "$PYD" -I "$CGATE" "${CGF:-$FLOOR}" "$CGWAIT" -- "$PYD" -I "$PROBE" "$PR/$n.json" -- "$@"; rc=$?
    [ $rc -eq 75 ] && [ "$FIXTURE" != 1 ] && { echo "cg: cgate floor ${CGF:-$FLOOR} MB not met within $CGWAIT s for $n; waiting again $(date -u +%FT%TZ)"; continue; }
    return $rc
  done
}
step() {   # step NAME cmd...   skip if DONE; refuse if FAILED present; log; marker; FAILED = log tail
  local n=$1; shift
  [ -f "$M/$n.DONE" ] && { say "skip $n (DONE)"; return 0; }
  [ -f "$M/$n.FAILED" ] && { say "$n.FAILED present from an earlier run: inspect, delete it, relaunch"; exit 1; }
  say "start $n"; local t0=$SECONDS
  "$@" >> "$LG/$n.log" 2>&1; local rc=$?
  [ $rc -eq 0 ] || fail "rc $rc: $(tail -3 "$LG/$n.log" | tr '\n' ' ' | cut -c1-400)" "$n" 1
  echo "wall_s=$((SECONDS - t0)) $(date -u +%FT%TZ)" > "$M/$n.DONE"; say "done $n ($((SECONDS - t0)) s)"
}
need_file() { [ -s "$1" ] || fail "missing or empty input $1" "${2:-PRE}" 5; }
wait_for() {   # wait_for file...   refuses on any DUMP_*.FAILED
  while :; do
    local f ok=1
    for f in "$IM"/DUMP_*.FAILED; do [ -e "$f" ] && { say "REFUSED: $f present: $(head -c 200 "$f")"; exit 3; }; done
    for f in "$@"; do [ -f "$f" ] || ok=0; done
    [ $ok = 1 ] && return 0
    [ -f "$OUT/STOP" ] && { say "STOP file present: ending"; exit 0; }
    sleep "$POLL"
  done
}
bits_all() {   # bits_all TAG SET SPEC BITSDIR NSH [extra args...]   one shard at a time
  local tag=$1 set=$2 spec=$3 bd=$4 nsh=$5; shift 5; local i; local CGF=$FLOOR_BITS   # dynamic scope: cg sees CGF
  for ((i = 0; i < nsh; i++)); do
    step "${tag}_$i" cg "${tag}_$i" "$PYN" "$DRV" bits --set "$set" --spec "$spec" --out "$bd" --shard "$i/$nsh" "$@"
    [ -f "$bd/DONE_${i}of${nsh}" ] || fail "bits rc 0 but $bd/DONE_${i}of${nsh} absent" "${tag}_$i" 1
  done
}
# ---- single instance
( set -o noclobber; echo $$ > "$OUT/read.running" ) 2> /dev/null || { echo "another read chain runs or died without cleanup ($OUT/read.running = $(cat "$OUT/read.running" 2> /dev/null)); verify the process, delete the file, relaunch"; exit 5; }
trap 'rm -f "$OUT/read.running"' EXIT
say "start pid $$ FIXTURE=$FIXTURE RUN=$RUN OUT=$OUT DD=$DD floor=$FLOOR MB cgate_wait=$CGWAIT s"
[ -f "$M/ALL.DONE" ] && { say "ALL.DONE present: nothing to do"; exit 0; }
cat > "$OUT/PATHS.txt" << EOF
dumps            $DD/{hc40,navtest,navtest_det}__{s0,s1,shuf}.npz
HC40 bits        $OUT/bits_hc40            (SPEC.json DONE_*of$NSH_HC bits_*_part*.npz)   -> D7 calib_d7.py --va-bits-hc40
CALIB            $OUT/CALIB.json  $OUT/CALIB.sha256                                       -> D7 calib_d7.py --va-calib
navtest bits     $OUT/bits_navtest         (arms VA VA-r VA-SHUF VA-GT0)                  -> D7 joint_read.py --va-bits
controls         $OUT/CONTROLS.json  $OUT/EXTERNAL.json  $OUT/EXTERNAL_DETAIL.json
quality          $OUT/QUALITY.json
read             $OUT/READ.json   $OUT/picks_navtest.npz                                  -> vagt/confirm  (vagt_confirm.py seams --picks)
probes           $OUT/probe/<step>.json (peak commit + wall per step)   logs $LG   markers $M
EOF
# ---- 0. pre-flight (every hard-coded path; HC40 cache + labels coverage; navtest cache coverage; F2 outcome)
if [ ! -f "$M/preflight.DONE" ]; then
  CGF=$FLOOR_BITS step preflight cg preflight "$PYN" "$EXTRAS" preflight
  cat "$LG/preflight.log" | grep -v "^cgate" | while IFS= read -r l; do say "preflight: $l"; done
fi
# ---- fixture inputs (FIXTURE=1 only: the dumps, token lists and the dump runner's markers)
if [ "$FIXTURE" = 1 ]; then
  mkdir -p "$IM" "$DD"
  step fixture_setup cg fixture_setup "$PYN" "$FIXSETUP" "$FX" "$DD" "$IM"
fi
# ============================================================== PHASE 1
if [ ! -f "$M/PHASE1.DONE" ]; then
  say "phase 1: waiting for $IM/DUMP_HC40_ASM.DONE"
  wait_for "$IM/DUMP_HC40_ASM.DONE"
  need_file "$DD/hc40__s0.npz"; need_file "$DD/hc40__s1.npz"
  CGF=$FLOOR_BITS step spec_hc40_p1 cg spec_hc40_p1 "$PYN" "$DRV" make-spec --set hc40 --phase 1 --s0 "$DD/hc40__s0.npz" --s1 "$DD/hc40__s1.npz" --out "$OUT/spec_hc40_p1.json"
  bits_all bits_hc40 hc40 "$OUT/spec_hc40_p1.json" "$OUT/bits_hc40" "$NSH_HC" "${BITS_HC_TOK[@]}"
  CGF=$FLOOR_BITS step calibrate cg calibrate "$PYN" "$DRV" calibrate --bits "$OUT/bits_hc40" --out "$OUT/CALIB.json" "${CAL_X[@]}"
  need_file "$OUT/CALIB.json" CALIB; need_file "$OUT/CALIB.sha256" CALIB
  SHA=$(sha256sum "$OUT/CALIB.json" | cut -d' ' -f1); SIDE=$(cut -d' ' -f1 < "$OUT/CALIB.sha256")
  [ "$SHA" = "$SIDE" ] || fail "CALIB.sha256 sidecar ($SIDE) != sha256 of CALIB.json ($SHA)" CALIB 1
  echo "$SHA" > "$M/CALIB.DONE"
  say "CALIB sha256 = $SHA   ($OUT/CALIB.json)  -> MM: register it, then write that sha (only) into $OUT/CALIB_REGISTERED"
  grep -q '"navtest_allowed": true' "$OUT/CALIB.json" || { say "CAL-NULL: navtest_allowed is not true (card outcome 3). Phase 2 would refuse. STOP; this is a result, not a failure."; date -u +%FT%TZ > "$M/CAL_NULL.STOP"; exit 7; }
  date -u +%FT%TZ > "$M/PHASE1.DONE"
fi
SHA=$(cat "$M/CALIB.DONE")
# ============================================================== MM gate: CALIB_REGISTERED
say "phase 2: waiting for $OUT/CALIB_REGISTERED, $IM/DUMP_NT_ASM.DONE, $IM/DUMP_NT_DET.DONE"
if [ "$FIXTURE" = 1 ] && [ ! -f "$OUT/CALIB_REGISTERED" ]; then
  say "FIXTURE: standing in for the MM, registering the sha"; printf '%s' "$SHA" > "$OUT/CALIB_REGISTERED"
fi
wait_for "$IM/DUMP_NT_ASM.DONE" "$IM/DUMP_NT_DET.DONE" "$OUT/CALIB_REGISTERED"
GOT=$(tr -d ' \r\n\t' < "$OUT/CALIB_REGISTERED")
[ "$GOT" = "$SHA" ] || { echo "CALIB_REGISTERED holds '$GOT' but CALIB.json sha256 is $SHA $(date -u +%FT%TZ)" > "$M/PHASE2.FAILED"; say "REFUSED: CALIB_REGISTERED ($GOT) != CALIB sha256 ($SHA). Fix the file (content = the sha only), delete PHASE2.FAILED, relaunch."; exit 6; }
rm -f "$M/PHASE2.FAILED"
say "CALIB_REGISTERED matches $SHA"
for h in s0 s1 shuf; do need_file "$DD/navtest__$h.npz"; need_file "$DD/navtest_det__$h.npz"; need_file "$DD/hc40__$h.npz"; done
# ============================================================== PHASE 2
step spec_navtest cg spec_navtest "$PYN" "$DRV" make-spec --set navtest --s0 "$DD/navtest__s0.npz" --s1 "$DD/navtest__s1.npz" --shuf "$DD/navtest__shuf.npz" --calib "$OUT/CALIB.json" --calib-sha256 "$SHA" --out "$OUT/spec_navtest.json" "${MS_NT_X[@]}"
bits_all bits_navtest navtest "$OUT/spec_navtest.json" "$OUT/bits_navtest" "$NSH_NT" "${BITS_NT_ALLOW[@]}" "${BITS_NT_TOK[@]}"
step controls cg controls "$PYN" "$DRV" controls --out "$OUT/CONTROLS.json" --n-gt0 "$N_GT0" --n-nomap "$N_NOMAP" --n-mono "$N_MONO"
if [ "$P2_HC40" = 1 ]; then      # C-SHUF / C-SHIFT need the HC40 phase-2 arms (VA-SHIFT3, VA-SHUF at tau*_0): a second HC40 sweep (~4 h UNVERIFIED)
  step spec_hc40_p2 cg spec_hc40_p2 "$PYN" "$DRV" make-spec --set hc40 --phase 2 --s0 "$DD/hc40__s0.npz" --s1 "$DD/hc40__s1.npz" --shuf "$DD/hc40__shuf.npz" --calib "$OUT/CALIB.json" --out "$OUT/spec_hc40_p2.json"
  bits_all bits_hc40p2 hc40 "$OUT/spec_hc40_p2.json" "$OUT/bits_hc40_p2" "$NSH_HC" "${BITS_HC_TOK[@]}"
  step p2controls cg p2controls "$PYN" "$EXTRAS" p2controls --bits "$OUT/bits_hc40_p2" --calib "$OUT/CALIB.json" --dd "$DD" --out "$OUT/P2_CONTROLS.json"
  P2ARG=(--p2 "$OUT/P2_CONTROLS.json")
else
  say "WARNING: P2_HC40=0: C-SHUF and C-SHIFT are NOT run; they stay PENDING and are absent from EXTERNAL.json (the read would treat the controls as complete: do not quote it as final)"
  P2ARG=()
fi
step det_tokens cg det_tokens "$PYN" "$EXTRAS" tokens-first-sorted --dump "$DD/navtest_det__s0.npz" --n "$DET_N" --out "$OUT/det_tokens.txt"
step det_spec cg det_spec "$PYN" "$EXTRAS" det-spec --spec "$OUT/spec_navtest.json" --out "$OUT/spec_navtest_det.json"
bits_all bits_navtest_det navtest "$OUT/spec_navtest_det.json" "$OUT/bits_navtest_det" 1 "${BITS_NT_ALLOW[@]}" --tokens-file "$OUT/det_tokens.txt"
step external cg external "$PYN" "$EXTRAS" external --dd "$DD" --nt-bits "$OUT/bits_navtest" --det-bits "$OUT/bits_navtest_det" --hc40-bits "$OUT/bits_hc40" --out "$OUT/EXTERNAL.json" "${P2ARG[@]}"
QFAIL=0
# quality is reported-not-deciding (card section 6): a SOFT step (subshell), its failure writes quality.FAILED but does not block the read
( step quality cg quality "$PYN" "$EXTRAS" quality --nt-bits "$OUT/bits_navtest" --hc40-bits "$OUT/bits_hc40" --calib "$OUT/CALIB.json" --dd "$DD" --out "$OUT/QUALITY.json" ) || QFAIL=1
step read cg read "$PYN" "$DRV" read --bits "$OUT/bits_navtest" --calib "$OUT/CALIB.json" --calib-sha256 "$SHA" --controls "$OUT/CONTROLS.json" --external "$OUT/EXTERNAL.json" --out "$OUT/READ.json" "${READ_X[@]}"
date -u +%FT%TZ > "$M/READ.DONE"; date -u +%FT%TZ > "$M/ALL.DONE"
say "READ DONE: $OUT/READ.json  $OUT/picks_navtest.npz  controls $OUT/CONTROLS.json $OUT/EXTERNAL.json  quality $OUT/QUALITY.json"
say "outcome: $(grep -a -A3 '"outcome"' "$OUT/READ.json" | tr -d '\n ' | cut -c1-300)"
say "NEXT: D7 calib_d7 / joint_read (vagt/joint/HANDOFF.md) and vagt/confirm (vagt_confirm.py seams --picks $OUT/picks_navtest.npz). CTRL-T and the four families stay PENDING in READ.json until then."
[ "$QFAIL" = 0 ] || { say "WARNING: quality step FAILED (see $M/quality.FAILED); the read is complete"; exit 9; }
exit 0
