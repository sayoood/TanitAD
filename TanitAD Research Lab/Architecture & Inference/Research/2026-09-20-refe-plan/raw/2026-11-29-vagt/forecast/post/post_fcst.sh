#!/bin/bash
# VAGT-FORECAST (H-VAGT-FCAST-1) post-training driver (build agent for the MM, 2026-12-02).  NOT launched by its author: the MM launches it (run_post_fcst.cmd, WMI detached, CREATE_NO_WINDOW).
# Runs, unattended, from "the three forecast heads finished training" to the J_F final read, stopping ONLY where the card requires an MM registration (CALIB_F sha256, sec 5) or a result ends the chain.
#
#   W0  F:/vagt_fcst_run/markers/CHAIN.DONE (refuse on any *.FAILED there) AND F:/vagt_run/markers/DUMP_ALL.DONE AND F:/vagt_run/read/markers/ALL.DONE + CALIB_REGISTERED
#       AND VT: HC40_ALL.DONE hc40.npz hc40_cal.json CHAIN.DONE nt.npz.  parents check (sec 9: VAGT not INVALID / CAL-NULL, VT m*_0 exists) -> BLOCKED.STOP (exit 3, a RESULT).
#   S1  stage_inputs.py stage (chain layout s0/s1/rep -> runner layout f0/f1/frep under FRUN; the runner's names do not match the chain's: see stage_inputs.py) + TAU0.txt from the VAGT CALIB.json
#   S2  run_forecast_dump.sh (READ-ONLY runner; it has its own memgate, GPU lock and cgate wrapper): HC40 + navtest dumps of f0 f1 frep (+ f0s, slot0-2, trk3 on HC40), CTRL-DET -> FDUMP_ALL.DONE
#   S3  HC40 tau grid bits of the three heads on the 2,247 READY tokens (vagt_check_run.py bits, UNCHANGED, spec from mk_fspec.py)
#   S4  calib_f.py taus (VAGT sec 6 tau rule, unchanged) -> CALIB_F_TAUS.json
#   S5  forecast_dump.py finalize (HC40: f0 f1 frep f0s) -> HC40 phase-2 bits on ALL 3,482 tokens (VA-F, VA-F-r, VA-F-REP, VA-F-SHIST, VA-TRK3)
#   S6  calib_f.py build -> CALIB_F.json + CALIB_F.sha256 (R*_JF by D7 sec 2's guard, every HC40 number, CTRL-HIST-SHUF).  navtest has NOT been read.
#   W2  >>> STOP for the MM <<<  register that sha256 in GOALS_AND_CLAIMS row H-VAGT-FCAST-1, THEN write it (only) into $FRUN/CALIB_F_REGISTERED; a mismatch refuses (exit 6)
#   S7  navtest finalize + bits (VA-F, VA-F-r, VA-F-REP) -> read_f.py (J_F, J_F-r, J_F-REP via joint_read's functions) -> $OUT/read/READ_F.json + joint_picks.npz   <- the PDMS point estimate
#   W4  ONE harness at a time: POST_VAGT.DONE|FAILED, D7.DONE|FAILED and the VDAC post driver ended (+ its tip export POST_TIP.DONE)
#   H   seams -> SMOKE=50 + full family chain -> selq -> confirm -> final_f.py finalize -> $OUT/READ_F_FINAL.json
# Markers: $FRUN/post/markers/<step>.DONE | POST_FCST.FAILED | POST_FCST.DONE | BLOCKED.STOP | CAL_NULL.STOP | INVALID.STOP | PENDING.STOP.  Log: $FRUN/post/POST_FCST.log (UTC).  Resumable: a re-run skips DONE steps.
# Exit codes: 0 done, 1 a step failed, 3 a precondition / parent blocker / *.FAILED upstream, 5 CALIB_F not navtest-allowed (pending control), 6 CALIB_F_REGISTERED mismatch, 7 CAL-NULL-F (a result), 8 INVALID (a result).
# Every python / bash step runs under cgate in a loop on rc 75 (floor 3500 small steps, 4000 bits steps, 5500 family chains).
# DRY=1: no waits; markers / logs / outputs only under vagt/forecast/post/dry; python steps get --help, bash steps bash -n.  Never writes F:.
set -u
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
DRY=${DRY:-0}
ART=E:/Projects/TanitAD-artifacts
P=$ART/vagt/forecast/post
FRUN=${FRUN:-F:/vagt_forecast_run}                      # the dump runner's FRUN (default F:/vagt_forecast_run), a NEW dir: nothing here writes under F:/vagt_run, F:/vdactrk_run, F:/vagt_fcst_run
[ "$DRY" = 1 ] && FRUN=$P/dry/frun
FCST=F:/vagt_fcst_run; VAGT=F:/vagt_run; VA=$VAGT/read; VT=F:/vdactrk_run; D7=$VAGT/joint
FDD=$FRUN/dumps; FIN=$FRUN/final_dumps; RD=$FRUN/read; OUT=$FRUN/final
M=$FRUN/post/markers; LG=$FRUN/post/logs; L=$FRUN/post/POST_FCST.log
mkdir -p "$M" "$LG" "$RD" "$OUT" "$FIN" "$FRUN/inputs"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export TEMP="$FRUN/post/tmp" TMP="$FRUN/post/tmp" TMPDIR="$FRUN/post/tmp"; mkdir -p "$FRUN/post/tmp"
psay() { echo "[$(date -u +%FT%TZ)] POST_FCST $*" >> "$L"; [ "$DRY" = 1 ] && echo "[$(date -u +%FT%TZ)] POST_FCST $*"; return 0; }
die() { echo "$1 $(date -u +%FT%TZ)" > "$M/POST_FCST.FAILED"; psay "FAILED: $1"; exit "${2:-1}"; }
stop() { echo "$2 $(date -u +%FT%TZ)" > "$M/$1.STOP"; psay "STOP $1: $2"; exit "${3:-1}"; }
CGP=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe        # also cgate's interpreter, as post_d7.sh
CGS=$ART/mm/commitlog/cgate.py
PYE=$CGP                                                         # calib / read / spec / stage: the interpreter calib_d7 and joint_read ran under
PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe              # vdt_confirm / d7_final: as post_d7.sh
PYN=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe           # the read driver's interpreter (run_vagt_read.sh)
DRV=$ART/vagt/read/vagt_check_run.py
FD=$ART/vagt/forecast/build/dump/forecast_dump.py
RUNNER=$ART/vagt/forecast/build/dump/run_forecast_dump.sh
VC=$ART/vdactrk/confirm/vdt_confirm.py
CTIP=$ART/vdactrk/confirm/tip
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
FAMSH="$CTIP/$PKR/raw/2026-11-28-datascale/run_fam_chain_ds.sh"
[ "$DRY" = 1 ] && FAMSH=$ART/vdactrk/post/dry/run_fam_chain_ds.sh
CTL=$ART/vagt/joint/logs/CONTROLS_real_after_d7fix.json         # the D7 reader's B-J1 real-data controls (CTRL-J-ORACLE / REG / C1), inherited unchanged (sec 6)
READY=$ART/vagt/forecast/build/HC40_F_READY.txt
# the environment a VAGT python needs (vagt_env.sh `vagt_env`, replicated: sourcing vagt_env.sh would mkdir under F:/vagt_run)
TIPV=$VAGT/tip
export_vagt_env() { export TANITAD_REFE_PKG="$TIPV/$PKR/refe" TANITAD_STACK="$TIPV/stack"; }
gated() {   # gated <floor_mb> <cmd...>
  local floor=$1 rc; shift
  if [ "$DRY" = 1 ]; then
    if [ "$1" = bash ]; then bash -n "$2"; return $?; fi
    "$CGP" -I "$CGS" 0 60 -- "$@" --help > /dev/null; return $?
  fi
  while :; do "$CGP" -I "$CGS" "$floor" 3600 -- "$@"; rc=$?; [ $rc -ne 75 ] && return $rc; psay "cgate $floor MB not met within 1 h; waiting again"; done
}
need() { [ "$DRY" = 1 ] || [ -f "$1" ]; }
done_() { echo "${2:-$(date -u +%FT%TZ)}" > "$M/$1.DONE"; psay "$1 DONE${2:+: $2}"; }
failed_upstream() {   # a marker ending exactly .FAILED at OUR inputs' producers (an `.aside_*` rename is history, not a refusal); VT: only its dump / chain markers (its POST.FAILED is not our input)
  local f; for f in "$FCST"/markers/*.FAILED "$VAGT"/markers/*.FAILED "$FRUN"/markers/*.FAILED "$VT"/markers/{DUMP,CHAIN,HC40,HC40_ALL,HC40_JOB,ASSEMBLE}.FAILED; do [ -e "$f" ] && { echo "$f"; return 0; }; done; return 1; }
waitf() {   # waitf file...   refuses on an upstream FAILED marker
  [ "$DRY" = 1 ] && return 0
  local f ok bad
  while :; do
    bad=$(failed_upstream); [ -n "$bad" ] && { psay "REFUSED: upstream failure marker $bad"; die "upstream failure marker $bad" 3; }
    ok=1; for f in "$@"; do [ -f "$f" ] || ok=0; done; [ $ok = 1 ] && return 0
    [ -f "$FRUN/STOP" ] && { psay "STOP file: ending"; exit 0; }
    sleep 300
  done
}
bitsrun() {   # bitsrun TAG SET SPEC OUTDIR NSH [extra args]   one shard at a time, each gated; a shard's DONE_ file is the resume point
  local tag=$1 set=$2 spec=$3 bd=$4 nsh=$5 i rc; shift 5
  for ((i = 0; i < nsh; i++)); do
    if [ ! -f "$M/${tag}_$i.DONE" ]; then
      ( export PYTHONPATH="F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896;C:/Users/Admin/navsim-crun/nuplan-devkit" VAGT_HC40_MC="F:/vagt_run/hc40_mc/cache"      # as run_vagt_read.sh; PYTHONPATH only for the navsim venv
        gated 4000 $PYN $DRV bits --set "$set" --spec "$spec" --out "$bd" --shard "$i/$nsh" "$@" >> "$LG/${tag}_$i.log" 2>&1 )
      rc=$?; [ $rc -eq 0 ] || die "bits $tag shard $i rc $rc: $(tail -2 "$LG/${tag}_$i.log" | tr '\n' ' ' | cut -c1-300)"
      [ "$DRY" = 1 ] || [ -f "$bd/DONE_${i}of${nsh}" ] || die "bits rc 0 but $bd/DONE_${i}of${nsh} absent ($tag)"
      done_ "${tag}_$i"
    fi
  done
}
jget() { "$PYE" -I -c "import json,sys;d=json.load(open(sys.argv[1]));print(d.get(sys.argv[2]))" "$1" "$2"; }

# ---- single instance, refusals
( set -o noclobber; echo $$ > "$FRUN/post_fcst.running" ) 2> /dev/null || { echo "another post_fcst runs or died ($FRUN/post_fcst.running = $(cat "$FRUN/post_fcst.running" 2>/dev/null)); verify the process, delete the file, relaunch"; exit 3; }
trap 'rm -f "$FRUN/post_fcst.running"' EXIT
[ -f "$M/POST_FCST.DONE" ] && { psay "POST_FCST.DONE present: nothing to do"; exit 0; }
for s in POST_FCST.FAILED BLOCKED.STOP; do [ -f "$M/$s" ] && { psay "$s present from an earlier run: inspect, move it aside, relaunch"; exit 1; }; done
psay "start pid $$ DRY=$DRY FRUN=$FRUN"

# ---- W0
waitf $FCST/markers/CHAIN.DONE $VAGT/markers/DUMP_ALL.DONE $VA/markers/ALL.DONE $VA/CALIB_REGISTERED $VT/markers/HC40_ALL.DONE $VT/hc40.npz $VT/hc40_cal.json $VT/markers/CHAIN.DONE $VT/nt.npz
if [ ! -f "$M/PARENTS.DONE" ]; then
  gated 3500 $PYE -I $P/stage_inputs.py parents --vagt-read $VA/READ.json --vt-cal $VT/hc40_cal.json > $LG/parents.log 2>&1
  rc=$?; [ $rc -eq 0 ] || stop BLOCKED "$(tail -1 $LG/parents.log | cut -c1-300)" 3
  done_ PARENTS
fi

# ---- S1 stage the heads into the runner's layout, TAU0.txt
if [ ! -f "$M/STAGE.DONE" ]; then
  gated 3500 $PYE -I $P/stage_inputs.py stage --fcst-run $FCST --frun $FRUN > $LG/stage.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "stage rc $rc: $(tail -2 $LG/stage.log | tr '\n' ' ' | cut -c1-300)"
  gated 3500 $PYE -I $P/stage_inputs.py tau0 --calib $VA/CALIB.json --out $FRUN/inputs/TAU0.txt >> $LG/stage.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "tau0 rc $rc: $(tail -2 $LG/stage.log | tr '\n' ' ' | cut -c1-300)"
  done_ STAGE
fi
TAU0=$( [ -s $FRUN/inputs/TAU0.txt ] && tr -d ' \r\n' < $FRUN/inputs/TAU0.txt || echo 0.5 )

# ---- S2 the dumps (the runner is resumable by its own markers and refuses, never waits, on a missing precondition)
if [ ! -f "$M/DUMP.DONE" ]; then
  if [ "$DRY" = 1 ]; then gated 3500 bash $RUNNER; rc=$?; else
    FRUN=$FRUN FTRAIN=$FRUN/train FARGV=$FRUN/inputs/argv gated 3500 bash $RUNNER >> $LG/dump_runner.log 2>&1; rc=$?; fi
  [ $rc -eq 0 ] || die "run_forecast_dump.sh rc $rc (3 precondition, 4 CTRL-PLAN, 5 population/control): $(tail -2 $LG/dump_runner.log 2>/dev/null | tr '\n' ' ' | cut -c1-300)" "$rc"
  [ "$DRY" = 1 ] || [ -f $FRUN/markers/FDUMP_ALL.DONE ] || die "runner rc 0 but $FRUN/markers/FDUMP_ALL.DONE absent"
  done_ DUMP
fi

# ---- S3 HC40 tau grid (ready tokens only)
if [ ! -f "$M/SPEC_GRID.DONE" ]; then
  gated 3500 $PYE -I $P/mk_fspec.py grid --dump-dir $FDD --out $RD/spec_hc40_grid.json > $LG/spec_grid.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "mk_fspec grid rc $rc: $(tail -2 $LG/spec_grid.log | tr '\n' ' ' | cut -c1-300)"
  done_ SPEC_GRID
fi
bitsrun bits_hc40_grid hc40 $RD/spec_hc40_grid.json $RD/bits_hc40_grid 3 --tokens-file $READY

# ---- S4 the tau rule
if [ ! -f "$M/TAUS.DONE" ]; then
  gated 3500 $PYE -I $P/calib_f.py taus --grid-bits $RD/bits_hc40_grid --parent-bits $VA/bits_hc40 --out $RD/CALIB_F_TAUS.json > $LG/taus.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "calib_f taus rc $rc: $(tail -2 $LG/taus.log | tr '\n' ' ' | cut -c1-300)"
  need $RD/CALIB_F_TAUS.json || die "CALIB_F_TAUS.json missing"
  done_ TAUS "$(tail -1 $LG/taus.log | cut -c1-200)"
fi
if [ "$DRY" != 1 ] && [ "$(jget $RD/CALIB_F_TAUS.json tau_star_F0)" = "None" ]; then
  # card sec 10 outcome 3: HF-s0 has no tau*_F0 -> CAL-NULL-F is a RESULT.  Write CALIB_F.json (+ sha) recording it, then stop; no navtest.
  gated 3500 $PYE -I $P/calib_f.py build --taus $RD/CALIB_F_TAUS.json --fin-bits $RD --parent-bits $VA/bits_hc40 --vt-cal $VT/hc40_cal.json --vt-hc40 $VT/hc40.npz --va-calib $VA/CALIB.json \
      --out $RD/CALIB_F.json --fin-dir $FIN --parent-dump-s0 $VAGT/dumps/hc40__s0.npz --trk3 $FDD/hc40__trk3.npz --parent-controls $VA/CONTROLS.json > $LG/calib_f_null.log 2>&1
  stop CAL_NULL "HF-s0 has no tau*_F0 (card sec 10 outcome 3, CAL-NULL-F; next: sec 11 read on HC40). $(tail -1 $LG/calib_f_null.log | cut -c1-200)" 7
fi

# ---- S5 finalize the HC40 dumps (fallback rows act at tau*_0 under each head's single tau*_F) + phase-2 bits on all 3,482 tokens
tau_of() { jget $RD/CALIB_F_TAUS.json "tau_star_$1"; }
finalize_one() {   # finalize_one SET HEAD TAUKEY
  local set=$1 h=$2 k=$3 t
  [ "$DRY" = 1 ] && t=0.5 || t=$(tau_of $k)
  [ "$t" = "None" ] && { psay "finalize $set $h skipped (tau*_$k is None: that head is CAL-NULL and its arm is not read)"; return 0; }
  [ -f "$M/FIN_${set}_$h.DONE" ] && return 0
  export_vagt_env
  gated 3500 $PYD_FIN $FD finalize --in $FDD/${set}__$h.npz --tau-fallback $TAU0 --tau-head $t --out $FIN/${set}__${h}__fin.npz >> $LG/finalize.log 2>&1
  local rc=$?; [ $rc -eq 0 ] || die "finalize $set $h rc $rc: $(tail -2 $LG/finalize.log | tr '\n' ' ' | cut -c1-300)"
  done_ "FIN_${set}_$h"
}
PYD_FIN=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
finalize_one hc40 f0 F0; finalize_one hc40 f1 F1; finalize_one hc40 frep FR; finalize_one hc40 f0s F0
if [ ! -f "$M/SPEC_HC40.DONE" ]; then
  gated 3500 $PYE -I $P/mk_fspec.py hc40 --fin-dir $FIN --raw-dir $FDD --taus $RD/CALIB_F_TAUS.json --tau0 $TAU0 --out $RD/spec_hc40_fin.json > $LG/spec_hc40.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "mk_fspec hc40 rc $rc: $(tail -2 $LG/spec_hc40.log | tr '\n' ' ' | cut -c1-300)"
  done_ SPEC_HC40
fi
bitsrun bits_hc40_fin hc40 $RD/spec_hc40_fin.json $RD/bits_hc40_fin 3

# ---- S6 CALIB_F (navtest never read)
if [ ! -f "$M/CALIBF.DONE" ]; then
  gated 3500 $PYE -I $P/calib_f.py build --taus $RD/CALIB_F_TAUS.json --fin-bits $RD/bits_hc40_fin --parent-bits $VA/bits_hc40 --vt-cal $VT/hc40_cal.json --vt-hc40 $VT/hc40.npz --va-calib $VA/CALIB.json \
      --out $RD/CALIB_F.json --fin-dir $FIN --parent-dump-s0 $VAGT/dumps/hc40__s0.npz --trk3 $FDD/hc40__trk3.npz --parent-controls $VA/CONTROLS.json > $LG/calib_f.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "calib_f build rc $rc: $(tail -2 $LG/calib_f.log | tr '\n' ' ' | cut -c1-300)"
  if [ "$DRY" != 1 ]; then
    need $RD/CALIB_F.json || die "CALIB_F.json missing"
    SHA=$(sha256sum $RD/CALIB_F.json | cut -d' ' -f1); [ "$SHA" = "$(cut -d' ' -f1 < $RD/CALIB_F.sha256)" ] || die "CALIB_F.sha256 sidecar != sha256 of CALIB_F.json"
  else SHA=dry; fi
  done_ CALIBF "$SHA"
  psay "CALIB_F sha256 = $SHA -> MM: register it in H-VAGT-FCAST-1, then write it (only) into $FRUN/CALIB_F_REGISTERED. $(grep -a ZZCALIB_F $LG/calib_f.log | cut -c1-300)"
fi
SHA=$(cat "$M/CALIBF.DONE")
if [ "$DRY" != 1 ]; then
  grep -q '"invalid": true' $RD/CALIB_F.json && stop INVALID "a sec 6 HC40 control failed (CALIB_F.json controls / failed_controls): fix and re-run that step, no bar moves (sec 10 outcome 1)" 8
  grep -q '"status": "BLOCKED' $RD/CALIB_F.json && stop BLOCKED "CALIB_F.json status BLOCKED (a parent has no operating point)" 3
  grep -q '"status": "CAL-NULL-F' $RD/CALIB_F.json && stop CAL_NULL "CAL-NULL-F at step 4 (sec 10 outcome 3; next: sec 11 read on HC40)" 7
  grep -q '"navtest_allowed": true' $RD/CALIB_F.json || stop PENDING "CALIB_F navtest_allowed is not true (a control is PENDING, absent is never PASS): see pending_controls in CALIB_F.json" 5
fi

# ---- W2 >>> the MM registers the sha256 <<<
psay "waiting for $FRUN/CALIB_F_REGISTERED (content = $SHA)"
waitf $FRUN/CALIB_F_REGISTERED
if [ "$DRY" != 1 ]; then
  GOT=$(tr -d ' \r\n\t' < $FRUN/CALIB_F_REGISTERED)
  [ "$GOT" = "$SHA" ] || { psay "REFUSED: CALIB_F_REGISTERED ($GOT) != CALIB_F sha256 ($SHA)"; exit 6; }
  psay "CALIB_F_REGISTERED matches $SHA"
fi

# ---- S7 navtest: finalize, bits, the J_F read
finalize_one navtest f0 F0; finalize_one navtest f1 F1; finalize_one navtest frep FR
if [ ! -f "$M/SPEC_NT.DONE" ]; then
  gated 3500 $PYE -I $P/mk_fspec.py navtest --fin-dir $FIN --taus $RD/CALIB_F.json --vagt-calib $VA/CALIB.json --calib-f-sha256 $SHA --out $RD/spec_navtest.json > $LG/spec_nt.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "mk_fspec navtest rc $rc: $(tail -2 $LG/spec_nt.log | tr '\n' ' ' | cut -c1-300)"
  done_ SPEC_NT
fi
bitsrun bits_navtest navtest $RD/spec_navtest.json $RD/bits_navtest 1
if [ ! -f "$M/FREAD.DONE" ]; then
  D7P=""; [ -f $D7/final/read/joint_picks.npz ] && D7P="--d7-picks $D7/final/read/joint_picks.npz"
  gated 3500 $PYE -I $P/read_f.py --calib-f $RD/CALIB_F.json --calib-f-sha256 $SHA --vt-cal $VT/hc40_cal.json --va-calib $VA/CALIB.json --vt-nt $VT/nt.npz --fin-bits $RD/bits_navtest \
      --parent-nt-bits $VA/bits_navtest --out $OUT/read --controls $CTL $D7P > $LG/read_f.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "read_f rc $rc: $(tail -2 $LG/read_f.log | tr '\n' ' ' | cut -c1-300)"
  need $OUT/read/READ_F.json && need $OUT/read/joint_picks.npz || die "READ_F.json or joint_picks.npz missing"
  done_ FREAD "$(grep -a ZZFREAD $LG/read_f.log | cut -c1-200)"
fi

# ---- W4 one harness at a time (VAGT final read, D7, the VDAC post driver, which also makes the shared tip export)
if [ "$DRY" != 1 ]; then
  until { [ -f $VAGT/post/markers/POST_VAGT.DONE ] || [ -f $VAGT/post/markers/POST_VAGT.FAILED ]; } && { [ -f $D7/markers/D7.DONE ] || [ -f $D7/markers/D7.FAILED ]; } \
        && { [ -f $VT/markers/POST.DONE ] || [ -f $VT/markers/POST.FAILED ]; }; do
    [ -f "$FRUN/STOP" ] && { psay "STOP file: ending"; exit 0; }
    sleep 300
  done
  [ -f $VT/markers/POST_TIP.DONE ] && [ -f "$FAMSH" ] || die "the tip export ($CTIP) is missing: the VDAC post driver did not make it" 3
fi

# ---- H seams -> family chains -> selq -> confirm -> final
if [ ! -f "$M/SEAMS.DONE" ]; then
  gated 3500 $PYT $VC seams --picks $OUT/read/joint_picks.npz --out $OUT > $LG/seams.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "seams rc $rc: $(tail -2 $LG/seams.log | tr '\n' ' ' | cut -c1-300)"
  done_ SEAMS
fi
A1=VTr
[ -f $OUT/seams/seams_info.json ] && grep -q '"vtr_absent": true' $OUT/seams/seams_info.json && A1=VT0
psay "family arms: VT(=J_F) $A1(=J_F-r)"
if [ ! -f "$M/FAMSMOKE.DONE" ]; then
  SMOKE=50 gated 5500 bash "$FAMSH" $OUT "$CTIP" VT $A1 > $LG/fam_smoke50.log 2>&1
  rc=$?; [ $rc -eq 0 ] && need $OUT/fam_smoke50/fam.DONE || die "SMOKE=50 family chain rc $rc: $(tail -2 $LG/fam_smoke50.log | tr '\n' ' ' | cut -c1-300)"
  done_ FAMSMOKE
fi
if [ ! -f "$M/FAM.DONE" ]; then
  [ "$DRY" != 1 ] && [ -f $OUT/fam/fam.FAILED ] && die "$OUT/fam/fam.FAILED present from an earlier run"
  gated 5500 bash "$FAMSH" $OUT "$CTIP" VT $A1 > $LG/fam.log 2>&1
  rc=$?; [ $rc -eq 0 ] && need $OUT/fam/fam.DONE || die "family chain rc $rc: $(tail -2 $LG/fam.log | tr '\n' ' ' | cut -c1-300)"
  done_ FAM
fi
if [ ! -f "$M/SELQ.DONE" ]; then
  gated 3500 $PYT $VC selq --dir $OUT --fam fam --tip "$CTIP" > $LG/selq.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "selq rc $rc: $(tail -2 $LG/selq.log | tr '\n' ' ' | cut -c1-300)"
  done_ SELQ
fi
if [ ! -f "$M/CONFIRM.DONE" ]; then
  gated 3500 $PYT $VC confirm --dir $OUT --fam fam --tip "$CTIP" --out $OUT > $LG/confirm.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "confirm rc $rc: $(tail -2 $LG/confirm.log | tr '\n' ' ' | cut -c1-300)"
  need $OUT/harness_vt.csv || die "$OUT/harness_vt.csv missing (a .PARTIAL file is never passed on)"
  done_ CONFIRM
fi
if [ ! -f "$M/FINAL.DONE" ]; then
  gated 3500 $PYT $P/final_f.py finalize --read $OUT/read/READ_F.json --calib-f $RD/CALIB_F.json --csv $OUT/harness_vt.csv --fam-dir $OUT/fam --tip "$CTIP" --out $OUT/READ_F_FINAL.json > $LG/final.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "final_f rc $rc: $(tail -2 $LG/final.log | tr '\n' ' ' | cut -c1-300)"
  done_ FINAL "$(tail -1 $LG/final.log | cut -c1-200)"
fi
date -u +%FT%TZ > "$M/POST_FCST.DONE"
psay "POST_FCST DONE: $OUT/READ_F_FINAL.json (delete when verified, by literal path: $OUT/fam/plans, $OUT/fam_smoke50/plans, $FIN/*.npz and $RD/bits_* are re-creatable from the dumps; $FRUN/dump_hc40, $FRUN/dump_nt, $FRUN/dump_nt_det are the runner's shards)"
