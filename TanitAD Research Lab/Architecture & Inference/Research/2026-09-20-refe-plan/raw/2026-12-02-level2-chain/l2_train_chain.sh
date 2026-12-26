#!/bin/bash
# LEVEL 2 chain B: training (seed 0 arms s0+red, seed 1 arm s1), OOF, selection.  Build agent 2026-12-02.  Run dir F:/l2_run.  Log: $RUN/CHAIN.log (UTC).  Modelled on vagt/forecast/chain/run_fcst_chain.sh.
# Order: 1 WAIT  forecast-head chain DONE (F:/vagt_fcst_run/markers/CHAIN.DONE) AND l2_pre's REPRO.DONE + PASS_CTRL.DONE; REFUSES on REPRO.FAILED / PASS_CTRL.FAILED; honours the brake inputs/HOLD
#        2 START inputs/TIP_COMMIT -> tip export -> checks a-d -> PRECISION.json (REPRO's pick) -> ship-manifest -> argv cross-check against the EXPORTED l2_gate           -> START_GATE.DONE
#        3 MINT two launch-gate PASS tokens on CPU (the gate runs its own smoke on CPU: no GPU, no lock): refe_l2_s0red (seed 0, arms s0,red) and refe_l2_s1                  -> MINT_s0red.DONE MINT_s1.DONE MINT.DONE
#        4 TRAIN seed 0 (s0red) then seed 1 (s1): memgate + GPU lock + l2_train.py with TANITAD_L2_GATE_TOKEN + asserts (trunk unchanged, ZG non-zero, 2,000 updates, ckpts)  -> TRAIN_s0red.DONE TRAIN_s1.DONE
#        5 OOF one trunk pass over both runs, all five saved steps (memgate + GPU lock)                                                                                   -> OOF.DONE
#        6 SELECTION per arm s0, s1, red (CPU, no lock): l2_cv.py writes cv_select_<arm>.json                                                                            -> CV_<arm>.DONE;  CHAIN.DONE
# Markers ($RUN/markers): WAIT.DONE TIP_EXPORT.DONE START_GATE.DONE MINT_*.DONE MINT.DONE TRAIN_*.DONE|.FAILED OOF.DONE|.FAILED CV_*.DONE CHAIN.DONE | CHAIN.FAILED.   Navtest is NOT touched here (Amendment 1 sec 2.6 owes a build first).
# Knobs: inputs/HOLD (brake: waits before each GPU stage) | inputs/SKIP_FCST_WAIT | L2_MINT_EARLY=1 (do START + MINT right after REPRO/PASS_CTRL, BEFORE waiting for the forecast heads: CPU-only, saves ~1 h of idle GPU) | DRY=1
# DRY=1 (+ DRY_TIP=<existing export>, DRY_STUB=<csv of: fcst>): checks run, python steps run with --help (and `refusals`, which is real, CPU, read-only), the mint / lock / train / OOF commands are PRINTED, RUN = level2/chain/dry/run.
source E:/Projects/TanitAD-artifacts/level2/chain/l2_env.sh
L2_JOB=l2-train; ME="{\"job\": \"$L2_JOB\", \"pid\": $$, \"host\": \"$(hostname)\"}"
set -u
M=$RUN/markers
STUB=${DRY_STUB:-}
stubbed() { [ "$DRY" = 1 ] || return 1; case ",$STUB," in *",$1,"*) return 0;; esac; return 1; }
die() { echo "$1 $(date -u +%FT%TZ)" > $M/CHAIN.FAILED; say "CHAIN FAILED: $1"; echo "CHAIN FAILED: $1"; exit 1; }
if [ "$DRY" != 1 ]; then
  ( set -o noclobber; echo $$ > "$RUN/chain.running" ) 2> /dev/null || { echo "another l2 train chain is running or died without cleanup ($RUN/chain.running = $(cat $RUN/chain.running 2>/dev/null)); verify with Get-CimInstance Win32_Process, then delete that file"; exit 9; }
  trap 'release_lock; rm -f "$RUN/chain.running"' EXIT
fi
say "TRAIN CHAIN start pid $$ DRY=$DRY RUN=$RUN MINT_EARLY=${L2_MINT_EARLY:-0} train need $(need_mb train_x) MB, mint need $(need_mb mint_x) MB"
[ -f $M/CHAIN.FAILED ] && { echo "CHAIN.FAILED present: $(cat $M/CHAIN.FAILED). Inspect, then delete it to resume."; exit 1; }
[ -f $M/CHAIN.DONE ] && { say "CHAIN.DONE present: nothing to do"; exit 0; }
R=$PKG/refe
PREC=$RUN/inputs/PRECISION.json
hold() { [ "$DRY" = 1 ] && return 0; local n=0; while [ -f $RUN/inputs/HOLD ]; do [ $((n % 30)) -eq 0 ] && say "HOLD present: waiting (the MM's brake)"; n=$((n+1)); sleep 60; done; }

# ============================================================ 1a. the controls' verdicts (always first: the mint binds the precision REPRO chose)
wait_controls() {
  [ -f $M/WAIT_CTRL.DONE ] && return 0
  if [ "$DRY" = 1 ]; then
    say "controls: REPRO.DONE $( [ -f $M/REPRO.DONE ] && echo yes || echo no) REPRO.FAILED $( [ -f $M/REPRO.FAILED ] && echo YES-REFUSE || echo no) PASS_CTRL.DONE $( [ -f $M/PASS_CTRL.DONE ] && echo yes || echo no) PASS_CTRL.FAILED $( [ -f $M/PASS_CTRL.FAILED ] && echo YES-REFUSE || echo no) -> the real chain would wait / refuse"
    return 0
  fi
  local n=0
  while :; do
    [ -f $M/REPRO.FAILED ] && die "CTRL-REPRO FAILED ($(cat $M/REPRO.FAILED)): the on-the-fly input is not the input the labels were cached against, Level 2 is INVALID (card sec 6). Not retried."
    [ -f $M/PASS_CTRL.FAILED ] && die "CTRL-PASS FAILED ($(cat $M/PASS_CTRL.FAILED)): the shared multi-model pass is not bit-identical to separate runs. Not retried."
    [ -f $M/REPRO.DONE ] && [ -f $M/PASS_CTRL.DONE ] && [ -f $PREC ] && break
    [ $((n % 30)) -eq 0 ] && say "waiting for l2_pre: REPRO.DONE $( [ -f $M/REPRO.DONE ] && echo y || echo n) PASS_CTRL.DONE $( [ -f $M/PASS_CTRL.DONE ] && echo y || echo n)"; n=$((n+1)); sleep 120
  done
  say "controls DONE: REPRO.DONE + PASS_CTRL.DONE; precision $(tr -d '\n ' < $PREC | cut -c1-200)"; date -u +%FT%TZ > $M/WAIT_CTRL.DONE
}
# ============================================================ 1b. the forecast heads first (PI ordering)
wait_fcst() {
  [ -f $M/WAIT.DONE ] && return 0
  if [ "$DRY" = 1 ]; then
    say "forecast chain marker $FCST_DONE: $( [ -f $FCST_DONE ] && echo PRESENT || echo 'absent -> the real chain would wait (poll 120 s)') | CHAIN.FAILED there: $( [ -f $FCST_FAILED ] && echo PRESENT || echo absent) | brake inputs/HOLD: $( [ -f $RUN/inputs/HOLD ] && echo PRESENT || echo absent)"
    return 0
  fi
  local n=0
  until [ -f $FCST_DONE ] || [ -f $RUN/inputs/SKIP_FCST_WAIT ]; do
    [ $((n % 15)) -eq 0 ] && say "waiting for the forecast-head chain ($FCST_DONE)$( [ -f $FCST_FAILED ] && echo ' [its CHAIN.FAILED is present: the MM decides; create inputs/SKIP_FCST_WAIT to proceed]')"; n=$((n+1)); sleep 120
  done
  hold
  say "forecast heads finished (or SKIP_FCST_WAIT); GPU lock holder now: $(cat "$LOCK" 2>/dev/null | cut -c1-80)"; date -u +%FT%TZ > $M/WAIT.DONE
}
wait_controls
[ "${L2_MINT_EARLY:-0}" = 1 ] || wait_fcst

# ============================================================ 2. START GATE
if [ ! -f $M/START_GATE.DONE ]; then
  export_tip; erc=$?
  if [ $erc -eq 3 ]; then echo "DRY: no TIP_COMMIT"; exit 3; fi
  [ $erc -eq 0 ] || die "tip export failed (see CHAIN.log)"
  [ -d "$PKG/refe" ] || die "no refe/ in the export $PKG"
  say "START GATE: commit ${L2_COMMIT:-?}"
  start_checks
  [ -n "$FAILS" ] && die "START GATE: $FAILS"
  if [ "$DRY" = 1 ] && { [ ! -f $PREC ] || ! grep -q '"tf32"' $PREC; }; then cp $RUN/logs/dry_synth_prec_a_pass.json $PREC 2>/dev/null && say "DRY: $PREC taken from the SYNTHETIC a_pass rehearsal (l2_pre DRY) - not a C1 result"; fi
  [ -f $PREC ] || die "no PRECISION.json (l2_pre writes it with REPRO.DONE)"
  # ship manifest (binds the exported tree to the commit)
  if [ "$DRY" = 1 ]; then
    dry "(cd $R && $PYD launch_gate.py ship-manifest --pkg $PKG --commit ${L2_COMMIT:-<TIP_COMMIT>} --git-dir $MIRROR/.git --repo-prefix \"$PKR/\" --out $PKG/SHIP_MANIFEST.json)  # must print ZZSHIP_OK"
    (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py ship-manifest --help > $RUN/logs/dry_ship_help.log 2>&1); say "DRY: launch_gate.py ship-manifest --help rc $?"
  elif [ ! -f "$PKG/SHIP_MANIFEST.json" ]; then
    memgate ship
    (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py ship-manifest --pkg "$PKG" --commit $L2_COMMIT --git-dir $MIRROR/.git --repo-prefix "$PKR/" --out "$PKG/SHIP_MANIFEST.json") > $RUN/logs/ship.log 2>&1
    grep -aq ZZSHIP_OK $RUN/logs/ship.log || die "ship-manifest not ZZSHIP_OK: $(tail -2 $RUN/logs/ship.log | tr '\n' ' ' | cut -c1-300)"
  fi
  # the two registered argvs against the EXPORTED l2_gate (exact flag set, every pinned value, all parser dests covered by G-DVB) and the gate's own `refusals`
  ra=$(cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD -I $CH/l2_argv_tool.py check "$R" "$RUN" "$PREC" 2>&1 | tr '\n' ' ')
  case "$ra" in *ZZL2_ARGV_OK*) say "argv check PASS: ${ra:0:200}";; *) die "argv cross-check FAILED: ${ra:0:400}";; esac
  for a in s0red s1; do
    P=refe_l2_$a; ARGS=$($PYD -I $CH/l2_argv_tool.py str $a "$RUN" "$PREC")
    (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py refusals --profile $P --args "$ARGS" > $RUN/logs/refusals_$a.log 2>&1); rrc=$?
    say "launch_gate.py refusals --profile $P (REAL, CPU, read-only): rc $rrc: $(tail -c 160 $RUN/logs/refusals_$a.log | tr '\n' ' ')"
    [ "$DRY" = 1 ] || [ $rrc -eq 0 ] || die "refusals for $P: $(tail -c 300 $RUN/logs/refusals_$a.log | tr '\n' ' ')"
  done
  if [ "$DRY" = 1 ]; then say "DRY: START GATE would write START_GATE.DONE"; else date -u +%FT%TZ > $M/START_GATE.DONE; say "START GATE DONE (commit $L2_COMMIT)"; fi
fi
COMMIT=${L2_COMMIT:-$(cat $RUN/tip.commit 2>/dev/null)}

# ============================================================ 3. MINT (CPU: launch_gate.py runs its own smoke with CUDA_VISIBLE_DEVICES=-1 and --device cpu; the commit gate is the CPU smoke's)
# Two tokens: refe_l2_s0red (seed-0 run) and refe_l2_s1.  (refe_l2_s0 / refe_l2_red alone are registered but NOT used: Amendment 1 sec 2.2 runs --arms s0,red as one pass.)
if [ ! -f $M/MINT.DONE ]; then
  rc_all=0
  for arm in s0red s1; do
    P=refe_l2_$arm; G=$RUN/gate_$arm; ARGS=$($PYD -I $CH/l2_argv_tool.py str $arm "$RUN" "$PREC")
    [ -f $M/MINT_$arm.FAILED ] && die "MINT_$arm.FAILED present from an earlier run: $(cat $M/MINT_$arm.FAILED)"
    [ -f $M/MINT_$arm.DONE ] && { say "MINT $arm: DONE marker, skip"; continue; }
    if ls $G/PASS_*.json > /dev/null 2>&1; then say "MINT $arm: token exists, skip"; date -u +%FT%TZ > $M/MINT_$arm.DONE; continue; fi
    if [ "$DRY" = 1 ]; then
      memgate mint_$arm
      (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py run --help > $RUN/logs/dry_run_help.log 2>&1); say "DRY: launch_gate.py run --help rc $?"
      dry "(cd $R && PYTHONPATH=$PYT_SIDE CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py run --profile $P --pkg $PKG --args \"$ARGS\" --out-dir $G > $G.log)  # then require $G/PASS_*.json -> MINT_$arm.DONE"
      continue
    fi
    memgate mint_$arm
    say "MINT $arm gate run start (CPU)"
    [ -f "$PYT_SIDE/pytest/__init__.py" ] || die "pytest side folder $PYT_SIDE missing (G-SUITE needs it)"
    (cd "$R" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$(cygpath -w "$PYT_SIDE")" $PYD launch_gate.py run --profile $P --pkg "$PKG" --args "$ARGS" --out-dir "$G" > $G.log 2>&1)
    rc=$?
    if ls $G/PASS_*.json > /dev/null 2>&1; then
      say "MINT $arm PASS: $(ls $G/PASS_*.json | head -1) (run rc $rc)"; date -u +%FT%TZ > $M/MINT_$arm.DONE
    else
      say "MINT $arm NOT PASS (rc $rc): see $G.log"; echo "rc $rc" > $M/MINT_$arm.FAILED; rc_all=1
    fi
  done
  [ $rc_all -eq 0 ] || die "a launch gate is not PASS: $(ls $M/MINT_*.FAILED 2>/dev/null | tr '\n' ' ')"
  [ "$DRY" = 1 ] || { date -u +%FT%TZ > $M/MINT.DONE; say "MINT DONE: tokens for s0red, s1"; }
fi
[ "${L2_MINT_EARLY:-0}" = 1 ] && wait_fcst

# ============================================================ 4. TRAIN seed 0 (arms s0,red) then seed 1 (arm s1)
TR() {   # $1 = s0red | s1 ; $2 = run dir name ; $3 = arms csv
  local a=$1 od=$RUN/runs/$2 arms=$3 ARGS TOK TA
  ARGS=$($PYD -I $CH/l2_argv_tool.py str $a "$RUN" "$PREC")
  [ -f $M/TRAIN_$a.DONE ] && return 0
  [ -f $M/TRAIN_$a.FAILED ] && die "TRAIN_$a.FAILED present from an earlier run"
  [ -e $od ] && [ -n "$(ls -A $od 2>/dev/null)" ] && die "$od is not empty and has no DONE marker (a run never writes over another; no resume exists): move it aside (it is this chain's own scratch)"
  if [ "$DRY" = 1 ]; then
    TOK=$(ls $RUN/gate_$a/PASS_*.json 2>/dev/null | head -1)
    memgate train_$a
    (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD -I l2_train.py --help > $RUN/logs/dry_train_help.log 2>&1); say "DRY: l2_train.py --help rc $? ($(grep -c -- '--arms' $RUN/logs/dry_train_help.log) lines name --arms)"
    dry "take_lock train_$a   # holder now: $(cat "$LOCK" 2>/dev/null | cut -c1-80)"
    dry "(cd $R && TANITAD_L2_GATE_TOKEN=${TOK:-$RUN/gate_$a/PASS_<sha>.json} $PYD l2_train.py $ARGS > $RUN/logs/train_$a.log)"
    dry "release_lock; require rc 0 + run.json, then l2_argv_tool.py assert_train $od $arms 2000 -> TRAIN_$a.DONE"
    return 0
  fi
  hold
  TOK=$(ls $RUN/gate_$a/PASS_*.json 2>/dev/null | head -1); [ -n "$TOK" ] || die "no PASS token for $a"
  memgate train_$a
  take_lock "train_$a"
  memgate train_$a
  say "TRAIN $a start (token $TOK): $ARGS"
  ( cd "$R" && TANITAD_L2_GATE_TOKEN="$TOK" $PYD l2_train.py $ARGS > $RUN/logs/train_$a.log 2>&1 )
  local rc=$?
  release_lock
  if [ $rc -ne 0 ] || [ ! -f $od/run.json ]; then echo "rc $rc" > $M/TRAIN_$a.FAILED; die "TRAIN $a rc $rc: $(tail -2 $RUN/logs/train_$a.log | tr '\n' ' ' | cut -c1-300)"; fi
  TA=$($PYD -I $CH/l2_argv_tool.py assert_train $od $arms 2000 2>&1 | tr '\n' ' ')
  case "$TA" in *ZZL2_TRAIN_OK*) ;; *) echo "assert: $TA" > $M/TRAIN_$a.FAILED; die "TRAIN $a post-train assert: ${TA:0:400}";; esac
  date -u +%FT%TZ > $M/TRAIN_$a.DONE; say "TRAIN $a DONE: $(grep -a ZZL2_TRAIN_DONE $RUN/logs/train_$a.log | tail -1) | ${TA:0:200}"
}
TR s0red l2_seed0 s0,red
TR s1 l2_seed1 s1

# ============================================================ 5. OOF (one trunk pass, all saved steps of both runs; GPU)
PCH=$($PYD -I -c "import json;d=json.load(open(r'$PREC'))['chosen'];print(d['trunk_precision'],d['scorer_precision'],d['tf32'],d['batch'])" 2>/dev/null); read TP SP TF BT <<< "$PCH"
OOF_ARGS="oof --runs $RUN/runs/l2_seed0,$RUN/runs/l2_seed1 --index $IDX --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib table --oof-batch ${BT:?no batch in PRECISION.json} --oof-steps 0,250,500,1000,2000 --trunk-precision ${TP:-bf16} --scorer-precision ${SP:-fp32} --tf32 ${TF:?no tf32 in PRECISION.json} --io-threads 6 --device cuda --out $RUN/oof"
if [ ! -f $M/OOF.DONE ]; then
  [ -f $M/OOF.FAILED ] && die "OOF.FAILED present from an earlier run"
  if [ "$DRY" = 1 ]; then
    memgate oof
    (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD -I l2_train.py oof --help > $RUN/logs/dry_oof_help.log 2>&1); say "DRY: l2_train.py oof --help rc $? ($(grep -c -- '--oof-steps' $RUN/logs/dry_oof_help.log) lines name --oof-steps)"
    dry "take_lock oof"; dry "(cd $R && $PYD l2_train.py $OOF_ARGS > $RUN/logs/oof.log)"; dry "release_lock; l2_argv_tool.py assert_oof $RUN/oof s0,red,s1 0,250,500,1000,2000 -> OOF.DONE"
  else
    [ -e $RUN/oof ] && [ -n "$(ls -A $RUN/oof 2>/dev/null)" ] && die "$RUN/oof is not empty and has no OOF.DONE (partial earlier attempt: move it aside)"
    hold
    memgate oof
    take_lock oof
    memgate oof
    say "OOF start: $OOF_ARGS"
    ( cd "$R" && $PYD l2_train.py $OOF_ARGS > $RUN/logs/oof.log 2>&1 )
    rc=$?
    release_lock
    if [ $rc -ne 0 ]; then echo "rc $rc" > $M/OOF.FAILED; die "OOF rc $rc: $(tail -2 $RUN/logs/oof.log | tr '\n' ' ' | cut -c1-300)"; fi
    oa=$($PYD -I $CH/l2_argv_tool.py assert_oof $RUN/oof s0,red,s1 0,250,500,1000,2000 2>&1 | tr '\n' ' ')
    case "$oa" in *ZZL2_OOF_OK*) ;; *) echo "assert: $oa" > $M/OOF.FAILED; die "OOF assert: ${oa:0:400}";; esac
    date -u +%FT%TZ > $M/OOF.DONE; say "OOF DONE: $(grep -a ZZL2_OOF_DONE $RUN/logs/oof.log | tail -1 | cut -c1-200)"
  fi
fi

# ============================================================ 6. SELECTION per arm (CPU, no lock; writes cv_select_<arm>.json BEFORE navtest is touched)
for A in s0 s1 red; do
  [ -f $M/CV_$A.DONE ] && continue
  if [ "$DRY" = 1 ]; then
    (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD -I l2_cv.py --help > $RUN/logs/dry_cv_help.log 2>&1); say "DRY: l2_cv.py --help rc $?"
    dry "(cd $R && CUDA_VISIBLE_DEVICES=-1 $PYD l2_cv.py --index $IDX --oof-dir $RUN/oof --arm $A --out $RUN/cv_select_$A.json > $RUN/logs/cv_$A.log)  then assert_cv -> CV_$A.DONE"
    continue
  fi
  memgate cv_$A
  [ -e $RUN/cv_select_$A.json ] && mv "$RUN/cv_select_$A.json" "$RUN/cv_select_$A.json.aside_$(date -u +%H%M%S)"
  (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD l2_cv.py --index $IDX --oof-dir $RUN/oof --arm $A --out $RUN/cv_select_$A.json > $RUN/logs/cv_$A.log 2>&1); rc=$?
  ca=$($PYD -I $CH/l2_argv_tool.py assert_cv $RUN/cv_select_$A.json 2>&1 | tr '\n' ' ')
  if [ $rc -ne 0 ]; then die "CV $A rc $rc: $(tail -2 $RUN/logs/cv_$A.log | tr '\n' ' ' | cut -c1-300)"; fi
  case "$ca" in *ZZL2_CV_OK*) date -u +%FT%TZ > $M/CV_$A.DONE; say "CV $A DONE: $(grep -a ZZL2_CV $RUN/logs/cv_$A.log | tail -1 | cut -c1-300)";; *) die "CV $A assert: ${ca:0:300}";; esac
done
if [ "$DRY" = 1 ]; then
  bash -n $CH/l2_train_chain.sh; say "DRY: bash -n l2_train_chain.sh rc $?"
  say "DRY complete: nothing minted, locked, trained or scored"; exit 0
fi
date -u +%FT%TZ > $M/CHAIN.DONE; say "CHAIN DONE (Level 2: $RUN/runs/l2_seed0, l2_seed1, oof, cv_select_{s0,s1,red}.json; navtest is NOT read here)"
