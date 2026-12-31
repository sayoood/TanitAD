#!/bin/bash
# pod_ctrl.sh [--dry] <chosen_step> -- RUNBOOK_X2X3 step 2 (CPU half) + step 6 on backend B_POD (AMENDMENT_ACK_X2X3_ADDENDUM2_POD P3/P4):
#   K0W  nt_controls.py k0-weights (+ its --mutate arm, must exit 3)               CPU
#   K7   nt_controls.py k7-trunk   (+ its --mutate arm, must exit 3)               CPU
#   K6   nt_k6.py on the chosen snapshot's seed-0 sample CSV                       CPU
#   STOP re-scored ON THE POD on the registered sample (navtrain_cache_score.py --official STOP)   CPU
#   K5   clause 1: R8_BLIND roll+score of the chosen snapshot must be < the pod's STOP             GPU (kit roll script takes the lock)
#        clause 2: wrong_token roll+score: turn-cell PDMS < the unmutated chosen R8_LEGAL's        GPU (pod_roll_wt.sh, see NOTES F1)
# Run ONLY after pod_k0.sh (ZZK0POD_DONE) and the EMA half of pod_sel.sh (ZZSEL_ema_DONE), with <chosen_step> from SELECTION.json.
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_ctrl.sh <chosen_step> > /workspace/r8ns/nt/x2x3/pod_ctrl.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> (nothing ran) | ZZCTRL_<K>_PASS per control | ZZCTRL_ALL_PASS | ZZCTRL_FAIL_<K> (stops at the first failure: PREREG 6 = no verdict).
# --dry prints every command and every refusal it would hit, runs none of them (CPU-read-only checks only).
set -u
RUNNER=pod_ctrl
. /workspace/r8ns/x2x3kit/pod_common.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
CH=${1:-}
if [ -z "$CH" ] && [ $DRY = 1 ]; then CH=12478; echo "DRY: no <chosen_step> given, printing with 12478 (the real run REFUSES without one)"; fi
case "$CH" in 1560|3120|6239|9359|12478) ;; *) refuse ZZREFUSE_bad_chosen_step "'$CH' (must be one of the 5 registered EMA steps)" 9;; esac
echo "pod_ctrl start $(date -u +%FT%TZ) host=$(hostname) chosen=$CH dry=$DRY"
pc_shim
grep -q ZZK0POD_DONE $X23/pod_k0.out 2>/dev/null || refuse ZZREFUSE_no_k0pod "$X23/pod_k0.out has no ZZK0POD_DONE" 9
grep -q ZZSEL_ema_DONE $X23/pod_sel.out 2>/dev/null || refuse ZZREFUSE_no_sel_ema "$X23/pod_sel.out has no ZZSEL_ema_DONE" 9
for f in $THETA_DEC $A1RUN/ckpt_0.pt $A1RUN/ckpt_ema_0.pt $A1RUN/metrics.jsonl $A1RUN/ckpt_ema_$CH.pt $SAMPLE $SAMPLE_INP $PY \
         $K/nt_controls.py $K/nt_common.py $K/nt_k6.py $PK/pod_k5_check.py $PK/pod_roll_wt.sh $PK/wrong_token_wrap.py $P/code/navsim_bars8.py \
         $C/tree/taniteval/adapters/navsim_ci.py $C/navtrain/navtrain_cache_score.py /home/nvidia/venvs/navsim-cpu/bin/python; do
  pc_need "$f" ZZREFUSE_missing_input
done
for s in 1560 3120 6239 9359 12478; do pc_need $A1RUN/ckpt_ema_$s.pt ZZREFUSE_missing_input; done
[ -d /home/nvidia/r8ns/nt/launch_tree ] || refuse ZZREFUSE_no_launch_tree "/home/nvidia/r8ns/nt/launch_tree (S2C; nt_controls NT_TREE)" 10
CSV=$X23/sample/scores/r8sel_ema${CH}_R8_LEGAL/r8sel_ema${CH}_R8_LEGAL.csv
for A in R8_LEGAL R8_LEGAL_s1; do
  [ -e $X23/sample/ema$CH/bridge/READY_$A ] || refuse ZZREFUSE_no_chosen_seam "$X23/sample/ema$CH/bridge/READY_$A" 10
  grep -qE '"status": *"PASS"' $X23/sample/scores/r8sel_ema${CH}_$A/r8sel_ema${CH}_$A.counts.json 2>/dev/null || refuse ZZREFUSE_chosen_score_not_pass "r8sel_ema${CH}_$A" 10
done
pc_gpu_info
pc_do "mkdir -p $X23/sample"
CTRLENV="NT_TREE=/home/nvidia/r8ns/nt/launch_tree"
fail() { echo "ZZCTRL_FAIL_$1 $2"; exit 3; }
# NOTE: nt_controls prints a JSON line + writes --out; the artifact is asserted ("PASS": true), the rc only gates the mutation arms.

# ---- K0W: every tensor of the warm-start saves == theta_DEC -------------------------------------------------------------------
if stage_done K0W; then echo "SKIP K0W"; else
  pc_do "nice -n 19 env $CTRLENV $PY $K/nt_controls.py k0-weights --theta-dec $THETA_DEC --ckpt0 $A1RUN/ckpt_0.pt --ema0 $A1RUN/ckpt_ema_0.pt --out $X23/K0_weights.json > $X23/K0_weights.log 2>&1"
  pc_assert_grep '"PASS": *true' $X23/K0_weights.json ZZCTRL_FAIL_K0W
  pc_do "nice -n 19 env $CTRLENV $PY $K/nt_controls.py k0-weights --theta-dec $THETA_DEC --ckpt0 $A1RUN/ckpt_0.pt --ema0 $A1RUN/ckpt_ema_0.pt --mutate --out $X23/K0_weights_MUTATE.json > $X23/K0_weights_mutate.log 2>&1; mrc=\$?; echo mutate_rc=\$mrc; [ \$mrc = 3 ] || { echo ZZCTRL_FAIL_K0W_mutation_arm_not_red; exit 3; }"
  pc_assert_grep '"PASS": *false' $X23/K0_weights_MUTATE.json ZZCTRL_FAIL_K0W_mutation_arm_not_red
  pc_emit ZZCTRL_K0W_PASS; stage_mark K0W
fi
# ---- K7: the trunk actually trained --------------------------------------------------------------------------------------------
if stage_done K7; then echo "SKIP K7"; else
  pc_do "nice -n 19 env $CTRLENV $PY $K/nt_controls.py k7-trunk --theta-dec $THETA_DEC --snapshots $A1RUN/ckpt_ema_1560.pt $A1RUN/ckpt_ema_3120.pt $A1RUN/ckpt_ema_6239.pt $A1RUN/ckpt_ema_9359.pt $A1RUN/ckpt_ema_12478.pt --metrics $A1RUN/metrics.jsonl --grad-share-at 1000,6250,12450 --out $X23/K7.json > $X23/K7.log 2>&1"
  pc_assert_grep '"PASS": *true' $X23/K7.json ZZCTRL_FAIL_K7
  pc_do "nice -n 19 env $CTRLENV $PY $K/nt_controls.py k7-trunk --theta-dec $THETA_DEC --snapshots $A1RUN/ckpt_ema_1560.pt --metrics $A1RUN/metrics.jsonl --mutate --out $X23/K7_MUTATE.json > $X23/K7_mutate.log 2>&1; mrc=\$?; echo mutate_rc=\$mrc; [ \$mrc = 3 ] || { echo ZZCTRL_FAIL_K7_mutation_arm_not_red; exit 3; }"
  pc_assert_grep '"PASS": *false' $X23/K7_MUTATE.json ZZCTRL_FAIL_K7_mutation_arm_not_red
  pc_emit ZZCTRL_K7_PASS; stage_mark K7
fi
# ---- K6: the estimator reads its known values on the chosen snapshot's own CSV ----------------------------------------------------
if stage_done K6; then echo "SKIP K6"; else
  pc_do "nice -n 19 $PY $K/nt_k6.py --bars $P/code/navsim_bars8.py --ci $C/tree/taniteval/adapters/navsim_ci.py --csv $CSV --sample $SAMPLE --out $X23/K6.json > $X23/K6.log 2>&1"
  pc_assert_grep '"PASS": *true' $X23/K6.json ZZCTRL_FAIL_K6
  pc_emit ZZCTRL_K6_PASS; stage_mark K6
fi
# ---- STOP re-scored on B_POD on the same sample tokens (K5 baseline; the kit's score call with --official STOP instead of --seam) --------
if stage_done STOPSAMPLE; then echo "SKIP STOPSAMPLE"; else
  pc_do "nice -n 19 ionice -c3 env CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=1 OMP_NUM_THREADS=6 python3 $C/navtrain/navtrain_cache_score.py score --profile thor --sample $SAMPLE --out $X23/sample --label r8sel_pod_STOP --official STOP --exp $N/nsexp/r8sel_navtrain --data $N/nsdata/openscene --maps $N/nsdata/maps > $X23/sample/score_r8sel_pod_STOP.log 2>&1"
  pc_assert_grep '"status": *"PASS"' $X23/sample/scores/r8sel_pod_STOP/r8sel_pod_STOP.counts.json ZZCTRL_FAIL_K5_stop_score
  pc_emit ZZCTRL_STOPSAMPLE_SCORED; stage_mark STOPSAMPLE
fi
# ---- K5 clause 1: BLIND (nav withheld AND scene blank per the arm) < STOP on the same backend, same tokens ------------------------------
if stage_done K5C1; then echo "SKIP K5C1"; else
  pc_do "bash $K/x2x3_roll_sample.sh a1blind $A1RUN/ckpt_ema_$CH.pt R8_BLIND > $X23/roll_a1blind.out 2>&1"
  pc_assert_grep 'ZZWROLLED_a1blind_R8_BLIND' $X23/roll_a1blind.out "ZZCTRL_FAIL_K5_blind_roll(G7: R8_BLIND refused on the navtrain split?)"
  pc_do "bash $K/x2x3_score_sample.sh a1blind R8_BLIND > $X23/score_a1blind.out 2>&1"
  pc_assert_grep 'ZZSCORED_r8sel_a1blind_R8_BLIND' $X23/score_a1blind.out ZZCTRL_FAIL_K5_blind_score
  stage_mark K5C1
fi
# ---- K5 clause 2: the wrong-token mutation roll (TURN_L/TURN_R swapped) ------------------------------------------------------------------
if stage_done K5C2; then echo "SKIP K5C2"; else
  pc_do "bash $PK/pod_roll_wt.sh a1wrongtoken $A1RUN/ckpt_ema_$CH.pt R8_LEGAL > $X23/roll_a1wrongtoken.out 2>&1"
  pc_assert_grep 'ZZWROLLED_a1wrongtoken_R8_LEGAL' $X23/roll_a1wrongtoken.out ZZCTRL_FAIL_K5_wrongtoken_roll
  pc_do "bash $K/x2x3_score_sample.sh a1wrongtoken R8_LEGAL > $X23/score_a1wrongtoken.out 2>&1"
  pc_assert_grep 'ZZSCORED_r8sel_a1wrongtoken_R8_LEGAL' $X23/score_a1wrongtoken.out ZZCTRL_FAIL_K5_wrongtoken_score
  stage_mark K5C2
fi
# ---- K5 verdict (both clauses) from the CSVs: pod_k5_check.py (stdlib; a mutation arm is built in: --self-test must be RED) -------------------
S=$X23/sample/scores
pc_do "$PY $PK/pod_k5_check.py --stop-csv $S/r8sel_pod_STOP/r8sel_pod_STOP.csv --blind-csv $S/r8sel_a1blind_R8_BLIND/r8sel_a1blind_R8_BLIND.csv --legal-csv $S/r8sel_ema${CH}_R8_LEGAL/r8sel_ema${CH}_R8_LEGAL.csv --wt-csv $S/r8sel_a1wrongtoken_R8_LEGAL/r8sel_a1wrongtoken_R8_LEGAL.csv --inputs $SAMPLE_INP --chosen $CH --out $X23/K5.json > $X23/K5.log 2>&1; echo k5_rc=\$?"
pc_assert_grep '"PASS": *true' $X23/K5.json ZZCTRL_FAIL_K5
pc_emit ZZCTRL_K5_PASS
pc_do "$PY $PK/pod_k5_check.py --self-test > $X23/K5_selftest.log 2>&1; strc=\$?; echo selftest_rc=\$strc; [ \$strc = 3 ] || { echo ZZCTRL_FAIL_K5_selftest_not_red; exit 3; }"
pc_emit "ZZCTRL_ALL_PASS $(date -u +%FT%TZ)"
pc_end
