#!/bin/bash
# LEVEL 2 chain A: the two real-C1 CONTROLS (CTRL-REPRO, CTRL-PASS) in the GPU-idle window after the dumps.  Build agent 2026-12-02.  Run dir F:/l2_run.  Log: $RUN/CHAIN.log (UTC).
# Order: 0 START (inputs/TIP_COMMIT -> tip export -> checks a-d)            -> START_PRE.DONE
#        1 wait for the GPU dump sequencer (mm/seq/after_shuf_seq.DONE; inputs/SKIP_SEQ_WAIT skips; inputs/HOLD_PRE is the brake)
#        2 CTRL-REPRO: commit memgate -> GPU lock -> l2_repro.py (declared (a) bf16/fp32 TF32 on b4, --sweep = (a)-(d) of Amendments 1+2) -> release lock -> precision pick (Amendment 1 sec 2.3)   -> REPRO.DONE | REPRO.FAILED
#        3 CTRL-PASS : commit memgate -> GPU lock -> l2_controls.py pass -> release lock (the lock is FREE between the two controls: the VDAC DET pass uses the GPU then)  -> PASS_CTRL.DONE | PASS_CTRL.FAILED
#        4 PRE.DONE (both controls ran to a verdict; the verdicts are the two markers above)
# Markers ($RUN/markers): TIP_EXPORT.DONE START_PRE.DONE SEQ_WAIT.DONE REPRO.DONE|REPRO.FAILED  PASS_CTRL.DONE|PASS_CTRL.FAILED  PRE.DONE | PRE.FAILED (a crash: not a verdict; delete it to resume)
#   REPRO.FAILED / PASS_CTRL.FAILED = the control returned exit 3 = a RESULT (recorded, never retried).  REPRO.DONE also writes $RUN/inputs/PRECISION.json (the setting training, OOF and navtest will use).
# DRY=1 (+ DRY_TIP=<existing export>, + DRY_STUB=<csv of: seq>): runs every check; python steps run with --help through the same wrappers, bash steps with bash -n; the repro/pass/lock commands are PRINTED, never run.
source E:/Projects/TanitAD-artifacts/level2/chain/l2_env.sh
L2_JOB=l2-pre; ME="{\"job\": \"$L2_JOB\", \"pid\": $$, \"host\": \"$(hostname)\"}"
set -u
M=$RUN/markers
CT=$RUN/controls
STUB=${DRY_STUB:-}
stubbed() { [ "$DRY" = 1 ] || return 1; case ",$STUB," in *",$1,"*) return 0;; esac; return 1; }
die() { echo "$1 $(date -u +%FT%TZ)" > $M/PRE.FAILED; say "PRE FAILED: $1"; echo "PRE FAILED: $1"; exit 1; }
if [ "$DRY" != 1 ]; then
  ( set -o noclobber; echo $$ > "$RUN/pre.running" ) 2> /dev/null || { echo "another l2_pre is running or died without cleanup ($RUN/pre.running = $(cat $RUN/pre.running 2>/dev/null)); verify with Get-CimInstance Win32_Process, then delete that file"; exit 9; }
  trap 'release_lock; rm -f "$RUN/pre.running"' EXIT
fi
say "PRE start pid $$ DRY=$DRY RUN=$RUN PRE need $(need_mb pre_x) MB (est $PRE_EST_MB x1.1 + reserve ${L2_PRE_RESERVE_MB:-0})"
[ -f $M/PRE.FAILED ] && { echo "PRE.FAILED present: $(cat $M/PRE.FAILED). Inspect, then delete it to resume."; exit 1; }
[ -f $M/PRE.DONE ] && { say "PRE.DONE present: nothing to do"; exit 0; }

# ============================================================ 0. START
if [ ! -f $M/START_PRE.DONE ]; then
  export_tip; erc=$?
  if [ $erc -eq 3 ]; then echo "DRY: no TIP_COMMIT"; exit 3; fi
  [ $erc -eq 0 ] || die "tip export failed (see CHAIN.log)"
  [ -d "$PKG/refe" ] || die "no refe/ in the export $PKG"
  say "START: commit ${L2_COMMIT:-?}"
  start_checks
  [ -n "$FAILS" ] && die "START: $FAILS"
  if [ "$DRY" = 1 ]; then say "DRY: START would write START_PRE.DONE"; else date -u +%FT%TZ > $M/START_PRE.DONE; say "START DONE (commit $L2_COMMIT)"; fi
fi

# ============================================================ 1. wait for the dump sequencer
if [ ! -f $M/SEQ_WAIT.DONE ]; then
  if [ "$DRY" = 1 ]; then
    say "sequencer marker $SEQ_DONE: $( [ -f $SEQ_DONE ] && echo PRESENT || echo 'absent -> the real chain would wait (poll 120 s)')"
    say "GPU lock now: $(cat "$LOCK" 2>/dev/null | cut -c1-100) | chain_active mark: $( [ -e "$MARK" ] && echo PRESENT || echo absent) | brake inputs/HOLD_PRE: $( [ -f $RUN/inputs/HOLD_PRE ] && echo PRESENT || echo absent)"
  else
    n=0
    until [ -f $SEQ_DONE ] || [ -f $RUN/inputs/SKIP_SEQ_WAIT ]; do
      [ $((n % 15)) -eq 0 ] && say "waiting for the dump sequencer ($SEQ_DONE); tail: $(tail -1 $ART/mm/seq/after_shuf_seq.log 2>/dev/null | cut -c1-160)"; n=$((n+1)); sleep 120
    done
    say "dump sequencer finished (or SKIP_SEQ_WAIT)"; date -u +%FT%TZ > $M/SEQ_WAIT.DONE
  fi
fi
hold() { [ "$DRY" = 1 ] && return 0; local n=0; while [ -f $RUN/inputs/HOLD_PRE ]; do [ $((n % 30)) -eq 0 ] && say "HOLD_PRE present: waiting"; n=$((n+1)); sleep 60; done; }

R=$PKG/refe
# ============================================================ 2. CTRL-REPRO  (MM_COMMANDS step 1; PASS iff argmax-agg32 agreement >= 99 % and median per-token max|dlogit| <= 0.01 for the declared combination; exit 0 PASS, 3 FAIL)
REPRO_ARGS="--index $IDX --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib table --trunk-precision bf16 --scorer-precision fp32 --tf32 on --n-tokens 300 --batch 4 --device cuda --sweep --also-per-source 50 --out $CT/ctrl_repro.json"
if [ ! -f $M/REPRO.DONE ] && [ ! -f $M/REPRO.FAILED ]; then
  if [ "$DRY" = 1 ]; then
    memgate pre_repro
    (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD -I l2_repro.py --help > $RUN/logs/dry_repro_help.log 2>&1); say "DRY: l2_repro.py --help rc $? ($(grep -c -- '--trunk-precision' $RUN/logs/dry_repro_help.log) lines name --trunk-precision)"
    dry "take_lock pre_repro   # holder now: $(cat "$LOCK" 2>/dev/null | cut -c1-80)"
    dry "(cd $R && $PYD l2_repro.py $REPRO_ARGS > $RUN/logs/repro.log)   # rc 0 PASS / 3 FAIL; then release_lock; then l2_argv_tool.py precision $CT/ctrl_repro.json $RUN/inputs/PRECISION.json -> REPRO.DONE | REPRO.FAILED"
    dry "release_lock"
    # the precision pick, rehearsed on SYNTHETIC reports, pass flags of (a):(b):(c):(d) (a passes / a fails and b passes / only c / only d / none): these are not C1 results
    for cs in a_pass:1:0:0:0 b_pass:0:1:0:0 c_pass:0:0:1:0 d_only:0:0:0:1 none:0:0:0:0; do
      nm=${cs%%:*}; rest=${cs#*:}; IFS=: read pa pb pc pd <<< "$rest"
      $PYD -I -c "
import json
mk=lambda p:{'pass':bool(p),'argmax_agg32_agreement':0.995 if p else 0.5,'median_max_abs_dlogit':0.001 if p else 0.5}
json.dump({'combos':{'trunk_bf16_scorer_fp32_tf32on_b4':mk($pa),'trunk_fp32_scorer_fp32_tf32on_b4':mk($pb),'trunk_fp32_scorer_fp32_tf32off_b4':mk($pc),'trunk_fp32_scorer_fp32_tf32off_b1':mk($pd)},'trunk_unchanged':True,'declared':{'trunk_precision':'bf16','scorer_precision':'fp32','tf32':'on','batch':4}},open(r'$RUN/logs/dry_synth_repro_$nm.json','w'))"
      out=$($PYD -I $CH/l2_argv_tool.py precision $RUN/logs/dry_synth_repro_$nm.json $RUN/logs/dry_synth_prec_$nm.json 2>&1); prc=$?; say "DRY: precision pick on SYNTHETIC '$nm': rc $prc -> $(echo "$out" | tail -1)"
    done
  else
    hold
    memgate pre_repro
    take_lock pre_repro
    memgate pre_repro
    say "CTRL-REPRO start"
    [ -e $CT/ctrl_repro.json ] && mv "$CT/ctrl_repro.json" "$CT/ctrl_repro.json.aside_$(date -u +%H%M%S)"
    (cd "$R" && $PYD l2_repro.py $REPRO_ARGS > $RUN/logs/repro.log 2>&1)
    rc=$?
    release_lock
    say "CTRL-REPRO rc $rc: $(grep -a ZZL2_REPRO $RUN/logs/repro.log | tail -1 | cut -c1-300)"
    if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then die "CTRL-REPRO crashed rc $rc: $(tail -2 $RUN/logs/repro.log | tr '\n' ' ' | cut -c1-300)"; fi
    [ -f $CT/ctrl_repro.json ] || die "CTRL-REPRO wrote no ctrl_repro.json (rc $rc)"
    pr=$($PYD -I $CH/l2_argv_tool.py precision $CT/ctrl_repro.json $RUN/inputs/PRECISION.json 2>&1 | tail -1)
    case "$pr" in
      ZZL2_PRECISION_OK*) date -u +%FT%TZ > $M/REPRO.DONE
          [ $rc -eq 3 ] && echo "declared setting (a) FAILED; Amendments 1+2 pick the first of (b) (c) (d) that passes: $pr" > $M/REPRO.NOTE
          say "REPRO DONE: $pr (repro rc $rc)";;
      *) echo "rc $rc; $pr" > $M/REPRO.FAILED; say "REPRO FAILED (INVALID per Amendment 1 sec 2.3): $pr";;
    esac
  fi
fi

# ============================================================ 3. CTRL-PASS  (MM_COMMANDS step 2; the GPU lock is released above: the VDAC DET pass may have it now)
PASS_ARGS="pass --index $IDX --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib table --device cuda --deterministic on --fixture spread --out $CT/ctrl_pass_real.json"   # AMENDMENT 3
if [ ! -f $M/PASS_CTRL.DONE ] && [ ! -f $M/PASS_CTRL.FAILED ]; then
  if [ "$DRY" = 1 ]; then
    memgate pre_pass
    (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD -I l2_controls.py pass --help > $RUN/logs/dry_pass_help.log 2>&1); say "DRY: l2_controls.py pass --help rc $? ($(grep -c -- '--calib-table' $RUN/logs/dry_pass_help.log) lines name --calib-table)"
    dry "take_lock pre_pass    # taken AFTER release_lock of the repro stage"
    dry "(cd $R && $PYD l2_controls.py $PASS_ARGS > $RUN/logs/ctrl_pass.log)   # rc 0 PASS / 3 FAIL; then release_lock -> PASS_CTRL.DONE | PASS_CTRL.FAILED"
    dry "release_lock"
  else
    hold
    memgate pre_pass
    take_lock pre_pass
    memgate pre_pass
    say "CTRL-PASS start"
    [ -e $CT/ctrl_pass_real.json ] && mv "$CT/ctrl_pass_real.json" "$CT/ctrl_pass_real.json.aside_$(date -u +%H%M%S)"
    (cd "$R" && CUBLAS_WORKSPACE_CONFIG=:4096:8 $PYD l2_controls.py $PASS_ARGS > $RUN/logs/ctrl_pass.log 2>&1)
    rc=$?
    release_lock
    say "CTRL-PASS rc $rc: $(grep -a ZZL2_CTRL_PASS $RUN/logs/ctrl_pass.log | tail -1 | cut -c1-300)"
    case $rc in
      0) date -u +%FT%TZ > $M/PASS_CTRL.DONE;;
      3) echo "rc 3: $(grep -a ZZL2_CTRL_PASS $RUN/logs/ctrl_pass.log | tail -1 | cut -c1-300)" > $M/PASS_CTRL.FAILED;;
      *) die "CTRL-PASS crashed rc $rc: $(tail -2 $RUN/logs/ctrl_pass.log | tr '\n' ' ' | cut -c1-300)";;
    esac
  fi
fi

# ============================================================ 4. end
if [ "$DRY" = 1 ]; then
  bash -n $CH/l2_pre.sh; say "DRY: bash -n l2_pre.sh rc $?"; bash -n $CH/l2_env.sh; say "DRY: bash -n l2_env.sh rc $?"
  say "DRY complete: nothing run on the GPU, no lock taken"; exit 0
fi
date -u +%FT%TZ > $M/PRE.DONE
say "PRE DONE: REPRO $(ls $M/REPRO.DONE $M/REPRO.FAILED 2>/dev/null | xargs -n1 basename | tr '\n' ' ') | PASS_CTRL $(ls $M/PASS_CTRL.DONE $M/PASS_CTRL.FAILED 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
