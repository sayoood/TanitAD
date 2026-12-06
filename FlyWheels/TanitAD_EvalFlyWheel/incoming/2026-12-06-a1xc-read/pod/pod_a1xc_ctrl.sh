#!/bin/bash
# pod_a1xc_ctrl.sh <chosen_step> [--dry] -- the sample-side controls of the A1X-C read, run on the CHOSEN snapshot BEFORE any navtest read.
# Derived from A1's pod_ctrl.sh. Differences (named): K0W is NOT run (A1X-C's warm start is A1's ckpt.pt, evidenced by R1/R2/R3 on Thor:
# a1x_stage_record.json R1_PASS, a1x_r3.json R3_PASS); K7 reads the 4 new EMA snapshots against theta_DEC with --grad-share-at 18700,24950 (the
# run's own --grad-share-at); the STOP sample re-score is REUSED from A1's pod outputs (same tokens, same backend, MEASURED 67.5714).
# Launch: nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_a1xc_ctrl bash /workspace/r8ns/x2x3kit/a1xc/pod_a1xc_ctrl.sh <step> > /workspace/r8ns/nt/x4c/pod_a1xc_ctrl.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> | ZZCTRL_K7_PASS | ZZCTRL_K6_PASS | ZZCTRL_K5_PASS | ZZCTRL_ALL_PASS | ZZCTRL_FAIL_<K>
set -u
RUNNER=pod_a1xc_ctrl
. /workspace/r8ns/x2x3kit/a1xc/pod_common_a1xc.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
CH=${1:-}
[ -z "$CH" ] && [ $DRY = 1 ] && { CH=24956; echo "DRY: no step given, printing with 24956"; }
case "$CH" in 15598|18717|21837|24956) ;; *) refuse ZZREFUSE_bad_chosen_step "'$CH' (must be one of the 4 registered EMA steps; the incumbent has no control: it needs no navtest read)" 9;; esac
echo "pod_a1xc_ctrl start $(date -u +%FT%TZ) chosen=$CH dry=$DRY"
pc_shim
grep -q ZZSEL_ema_DONE $X23/pod_a1xc_sel.out 2>/dev/null || refuse ZZREFUSE_no_sel_ema "$X23/pod_a1xc_sel.out has no ZZSEL_ema_DONE" 9
STOPCSV=$A1_X23/sample/scores/r8sel_pod_STOP/r8sel_pod_STOP.csv
for f in $THETA_DEC $A1XRUN/metrics.jsonl $A1XRUN/ckpt_ema_$CH.pt $SAMPLE $SAMPLE_INP $PY $STOPCSV $PK/pod_k5_check.py $PK/wrong_token_wrap.py \
         $PK/x2x3/nt_k6.py $PK/x2x3/nt_controls.py $P/code/navsim_bars8.py $C/tree/taniteval/adapters/navsim_ci.py; do pc_need "$f" ZZREFUSE_missing_input; done
for s in $A1X_STEPS; do pc_need $A1XRUN/ckpt_ema_$s.pt ZZREFUSE_missing_input; done
[ -d /home/nvidia/r8ns/nt/launch_tree ] || refuse ZZREFUSE_no_launch_tree "/home/nvidia/r8ns/nt/launch_tree" 10
CSV=$X23/sample/scores/r8sel_ema${CH}_R8_LEGAL/r8sel_ema${CH}_R8_LEGAL.csv
for A in R8_LEGAL R8_LEGAL_s1; do
  [ -e $X23/sample/ema$CH/bridge/READY_$A ] || refuse ZZREFUSE_no_chosen_seam "$X23/sample/ema$CH/bridge/READY_$A" 10
  grep -qE '"status": *"PASS"' $X23/sample/scores/r8sel_ema${CH}_$A/r8sel_ema${CH}_$A.counts.json 2>/dev/null || refuse ZZREFUSE_chosen_score_not_pass "$A" 10
done
pc_gpu_info; pc_do "mkdir -p $X23/sample"
XK=/workspace/r8ns/x2x3kit; NC=$XK/x2x3/nt_controls.py; CTRLENV="NT_TREE=/home/nvidia/r8ns/nt/launch_tree"
SN=""; for s in $A1X_STEPS; do SN="$SN $A1XRUN/ckpt_ema_$s.pt"; done
if stage_done K7; then echo "SKIP K7"; else
  pc_do "nice -n 19 env $CTRLENV $PY $NC k7-trunk --theta-dec $THETA_DEC --snapshots$SN --metrics $A1XRUN/metrics.jsonl --grad-share-at 18700,24950 --out $X23/K7.json > $X23/K7.log 2>&1"
  pc_assert_grep '"PASS": *true' $X23/K7.json ZZCTRL_FAIL_K7
  pc_do "nice -n 19 env $CTRLENV $PY $NC k7-trunk --theta-dec $THETA_DEC --snapshots $A1XRUN/ckpt_ema_15598.pt --metrics $A1XRUN/metrics.jsonl --mutate --out $X23/K7_MUTATE.json > $X23/K7_mutate.log 2>&1; mrc=\$?; echo mutate_rc=\$mrc; [ \$mrc = 3 ] || { echo ZZCTRL_FAIL_K7_mutation_arm_not_red; exit 3; }"
  pc_assert_grep '"PASS": *false' $X23/K7_MUTATE.json ZZCTRL_FAIL_K7_mutation_arm_not_red
  pc_emit ZZCTRL_K7_PASS; stage_mark K7
fi
if stage_done K6; then echo "SKIP K6"; else
  pc_do "nice -n 19 $PY $XK/x2x3/nt_k6.py --bars $P/code/navsim_bars8.py --ci $C/tree/taniteval/adapters/navsim_ci.py --csv $CSV --sample $SAMPLE --out $X23/K6.json > $X23/K6.log 2>&1"
  pc_assert_grep '"PASS": *true' $X23/K6.json ZZCTRL_FAIL_K6
  pc_emit ZZCTRL_K6_PASS; stage_mark K6
fi
if stage_done K5C1; then echo "SKIP K5C1"; else
  pc_do "bash $K/a1xc_roll_sample.sh xcblind $A1XRUN/ckpt_ema_$CH.pt R8_BLIND > $X23/roll_xcblind.out 2>&1"
  pc_assert_grep 'ZZWROLLED_xcblind_R8_BLIND' $X23/roll_xcblind.out ZZCTRL_FAIL_K5_blind_roll
  pc_do "bash $K/a1xc_score_sample.sh xcblind R8_BLIND > $X23/score_xcblind.out 2>&1"
  pc_assert_grep 'ZZSCORED_r8sel_xcblind_R8_BLIND' $X23/score_xcblind.out ZZCTRL_FAIL_K5_blind_score
  stage_mark K5C1
fi
if stage_done K5C2; then echo "SKIP K5C2"; else
  pc_do "bash $K/pod_roll_wt_a1xc.sh xcwrongtoken $A1XRUN/ckpt_ema_$CH.pt R8_LEGAL > $X23/roll_xcwrongtoken.out 2>&1"
  pc_assert_grep 'ZZWROLLED_xcwrongtoken_R8_LEGAL' $X23/roll_xcwrongtoken.out ZZCTRL_FAIL_K5_wrongtoken_roll
  pc_do "bash $K/a1xc_score_sample.sh xcwrongtoken R8_LEGAL > $X23/score_xcwrongtoken.out 2>&1"
  pc_assert_grep 'ZZSCORED_r8sel_xcwrongtoken_R8_LEGAL' $X23/score_xcwrongtoken.out ZZCTRL_FAIL_K5_wrongtoken_score
  stage_mark K5C2
fi
S=$X23/sample/scores
pc_do "$PY $XK/pod_k5_check.py --stop-csv $STOPCSV --blind-csv $S/r8sel_xcblind_R8_BLIND/r8sel_xcblind_R8_BLIND.csv --legal-csv $CSV --wt-csv $S/r8sel_xcwrongtoken_R8_LEGAL/r8sel_xcwrongtoken_R8_LEGAL.csv --inputs $SAMPLE_INP --chosen $CH --out $X23/K5.json > $X23/K5.log 2>&1; echo k5_rc=\$?"
pc_assert_grep '"PASS": *true' $X23/K5.json ZZCTRL_FAIL_K5
pc_emit ZZCTRL_K5_PASS
pc_do "$PY $XK/pod_k5_check.py --self-test > $X23/K5_selftest.log 2>&1; strc=\$?; [ \$strc = 3 ] || { echo ZZCTRL_FAIL_K5_selftest_not_red; exit 3; }"
pc_emit "ZZCTRL_ALL_PASS $(date -u +%FT%TZ)"
pc_end
