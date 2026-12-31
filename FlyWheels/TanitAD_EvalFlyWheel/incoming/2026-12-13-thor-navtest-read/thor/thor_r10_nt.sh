#!/bin/bash
# thor_r10_nt.sh <r10bev|r10wps> [--dry] -- JOBS 2 and 3: the ONE navtest read of ONE EMA snapshot (21,837) of an R10 arm, ON THOR. Ported from pod_r10_nt.sh; refusals kept by name.
#   R10-BEV: the sealed read (PREREG_R10BEV.md blob f40878bd + AMENDMENT_B_THOR.md once the PI accepts it).   R10-WPS: DIAGNOSTIC only (MM D10): export R10_ADMIT_STOPPED=1 (thor_run_queue.sh does, and prints it).
#   1. SMOKE20 (validation only, never quoted)  GPU     2. FULL: R8_LEGAL + R8_LEGAL_s1, 12,146 tokens  GPU     3. scoring on the Thor CPU (tag rb | rw)  CPU
# The partner is THIS kit's Thor A1X-C read of the SAME step ($A1XC_THOR, job 1), never the pod's banked read (same-backend rule).
# THE GO: the arm's read needs the PI's go. The runner tests `[ -s $THOR_ACK ]` (thor_env.sh: $NTD/AMENDMENT_ACK_THOR_<ARM>.txt = /home/nvidia/r8ns/nt/AMENDMENT_ACK_THOR_R10BEV.txt); it never writes it.
# Markers: ZZREFUSE_<why> | ZZROLLED_<tag>_<mode> | ZZSCORED_r8nt_<tag>_<arm> | ZZFAIL_<stage> | ZZR10NT_ALL_DONE_<ARM>
set -u
ARG=${1:-}
case "$ARG" in r10bev|r10wps) ;; *) echo "ZZREFUSE_bad_arm '$ARG' (usage: thor_r10_nt.sh <r10bev|r10wps> [--dry])"; exit 9;; esac
export THOR_JOB=$ARG; RUNNER=thor_r10_nt_$ARG
. "${THOR_KIT:-/home/nvidia/r8ns/nt/r10read_kit}/thor_common.sh"
. $K/thor_queue.sh; . $K/thor_prep.sh
shift; pc_args "$@"
CH=$THOR_STEP
echo "thor_r10_nt start $(date -u +%FT%TZ) arm=$THOR_JOB tag=$THOR_TAG step=$CH dry=$DRY admit_stopped=${R10_ADMIT_STOPPED:-0}"
tq_trainer_check
# (1) the PI's go for THIS read (the MM writes it; no script of this kit does)
[ -s $THOR_ACK ] || refuse ZZREFUSE_no_go_ack "$THOR_ACK (the MM writes it with the PI's read go; never this script)" 10
pc_shim
# (2) the arm's run: finished (BEV) or PI-stopped + opt-in (WPS diagnostic, D10); the checkpoint, the metrics, the zero-grad record
R10STOPPED=0
if [ "${R10_ADMIT_STOPPED:-}" = 1 ] && [ "$THOR_JOB" = r10wps ] && [ -s $THOR_RUN/STOPPED.json ]; then R10STOPPED=1; fi
if [ "$THOR_JOB" = r10wps ] && [ $R10STOPPED = 0 ]; then refuse ZZREFUSE_run_not_done "R10-WPS was stopped by the PI: only the DIAGNOSTIC read exists (export R10_ADMIT_STOPPED=1, MM D10)" 10; fi
if [ $R10STOPPED = 1 ]; then
  grep -qE '"done": *true' $THOR_RUN/summary.json 2>/dev/null && refuse ZZREFUSE_stopped_and_done "$THOR_RUN has STOPPED.json AND a done summary.json (ambiguous; D10)" 10
  grep -qE '"stopped": *true' $THOR_RUN/STOPPED.json 2>/dev/null || refuse ZZREFUSE_stopped_not_stopped "$THOR_RUN/STOPPED.json does not say stopped: true" 10
  pc_need $THOR_RUN/zerograd_gate_stopped.json ZZREFUSE_missing_zerograd
else
  grep -qE '"done": *true' $THOR_RUN/summary.json 2>/dev/null || refuse ZZREFUSE_run_not_done "$THOR_RUN/summary.json (R10-BEV is still training: it ends at step 24,956)" 10
  grep -qE '"final_step": *24956' $THOR_RUN/summary.json 2>/dev/null || refuse ZZREFUSE_run_not_final "$THOR_RUN/summary.json final_step != 24956" 10
  pc_need $THOR_RUN/zerograd_gate.json ZZREFUSE_missing_zerograd
fi
pc_need $THOR_RUN/metrics.jsonl ZZREFUSE_missing_metrics
CK=$THOR_RUN/ckpt_ema_$CH.pt
pc_need $CK ZZREFUSE_missing_ckpt
# (3) MM D1+D2: the control exists, was read at THIS step, ON THIS BACKEND
if grep -q ZZNT_ALL_DONE $A1XC_THOR/THOR_MARKERS.txt 2>/dev/null; then
  XCH=$(grep -oE 'chosen=[0-9]+' $A1XC_THOR/THOR_MARKERS.txt | head -1 | cut -d= -f2)
  [ "$XCH" = "$CH" ] || refuse ZZREFUSE_step_not_the_control_step "arm step $CH != the step the Thor A1X-C read used ('$XCH') (MM D2)" 9
else tq_dep ZZREFUSE_a1xc_read_not_done "$A1XC_THOR/THOR_MARKERS.txt has no ZZNT_ALL_DONE (job 1, the SAME-BACKEND comparator, must be read first)"; fi
# (4) MM D8: the arm's OWN tree (pinned launch commit), config, battery dir, md5 record
tp_pin
tp_tree
tp_batt
[ -s "$CFG" ] || refuse ZZREFUSE_arm_config "$CFG (the arm's own run-dir config.json; never A1's bridge config)" 10
tp_md5; MD5=$THOR_CKPT_MD5
# (4b) D8(e): every file the arm's recorded eval override names exists and is non-empty (this disk: nothing to md5-pair)
OVJ=$THOR_TREE/$THOR_OVERRIDE_REL; BJ=$THOR_BATT/refcv8_eval_remap_devbox.json
if [ $DRY = 1 ] && { [ ! -s "$OVJ" ] || [ $TP_PLANNED = 1 ]; }; then
  echo "DRY_ASSUME D8(e) (tree/battery dir planned above): $BJ byte-equal to $OVJ; R8_BATTERY_CODE=$THOR_BATT; every path the override json names exists (arm_eval_override_file)"
else
  [ -s "$OVJ" ] || refuse ZZREFUSE_arm_batt "the arm's recorded eval override '$OVJ' is missing in the tree" 10
  cmp -s "$BJ" "$OVJ" || refuse ZZREFUSE_arm_batt "$BJ is missing or not byte-equal to $OVJ" 10
  cmp -s "$THOR_BATT/r8_repoint.py" "$THOR_BATT_BASE/r8_repoint.py" || refuse ZZREFUSE_arm_batt "$THOR_BATT/r8_repoint.py differs from $THOR_BATT_BASE/r8_repoint.py" 10
  [ "${R8_BATTERY_CODE:-}" = "$THOR_BATT" ] || refuse ZZREFUSE_arm_batt "R8_BATTERY_CODE='${R8_BATTERY_CODE:-}' != $THOR_BATT" 10
  OVN=$(python3 -c 'import json,sys
d=json.load(open(sys.argv[1], encoding="utf-8"))
assert isinstance(d, dict) and d
for k, v in d.items():
    assert isinstance(v, str) and v.startswith("/") and "\n" not in v
    print(v)' "$OVJ" 2>/dev/null)
  [ -n "$OVN" ] || refuse ZZREFUSE_arm_eval_override_file "$OVJ is not a non-empty JSON object whose values are absolute paths" 10
  while IFS= read -r OVF; do OVF=${OVF%$'\r'}; [ -n "$OVF" ] || continue; [ -s "$OVF" ] || refuse ZZREFUSE_arm_eval_override_file "$OVF" 10; done <<< "$OVN"
fi
# (5) D8(c) reachability on the BUILT model (CPU, before any roll): r10_reach_thor.py = the pod's r10_reach.py + a check for R10-BEV (which had none). Artifact assertion, never an rc.
pc_do "cd $THOR_X && $PY $K/r10_reach_thor.py --arm $THOR_JOB --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $THOR_TREE --out $THOR_X/r10_reach.json > $THOR_X/r10_reach.out 2>&1"
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\"verdict\": *\"PASS\"' $THOR_X/r10_reach.json   [else ZZREFUSE_lever_unreachable]"
else grep -qE '"verdict": *"PASS"' $THOR_X/r10_reach.json 2>/dev/null || refuse ZZREFUSE_lever_unreachable "$THOR_X/r10_reach.json is not a PASS (see $THOR_X/r10_reach.out)" 10; fi
# (6) D8(d): the EQ-A1XC control must have PASSED under THIS tree before the arm's real read opens
EQJ=$THOR_X/eq_a1xc/EQ_A1XC.json
if { grep -qE '"verdict": *"PASS"' $EQJ 2>/dev/null && grep -qE "\"tree_commit\": *\"$THOR_TREE_COMMIT\"" $EQJ 2>/dev/null; }; then :; else tq_dep ZZREFUSE_eq_a1xc_not_pass "$EQJ is missing, not PASS, or from another tree (run thor_r10_eq.sh $THOR_JOB first; D8 d)"; fi
for f in $PREP/shard_k0of4.json $PREP/shard_k1of4.json $PREP/shard_k2of4.json $PREP/shard_k3of4.json $X/controls/STOP_navtest.csv \
         $NX/r8nt_score.py /home/nvidia/navsim-thor/code/thor/thor_pool.py /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py \
         $NX/score_navtest8_thor.py $C/thor/r8ns_bridge_wrap.py $NT/nsexp/w3_navtest_v1 $NT/nsdata/maps $NT/nsdata/openscene $CK $PY /home/nvidia/venvs/navsim-cpu/bin/python; do
  pc_need "$f" ZZREFUSE_missing_input
done
tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check
pc_gpu_info; pc_do "mkdir -p $X23/navtest"
if stage_done smoke; then echo "SKIP smoke"; else pc_roll_nt $THOR_TAG $CK $MD5 none SMOKE20; stage_mark smoke; fi
if stage_done full; then echo "SKIP full"; else pc_roll_nt $THOR_TAG $CK $MD5 none FULL; stage_mark full; fi
pc_score_all "$THOR_TAG|$THOR_TAG|R8_LEGAL=$X23/navtest/$THOR_TAG/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/$THOR_TAG/bridge_navtest/seam_R8_LEGAL_s1.npz"
pc_do "echo \"ZZR10NT_ALL_DONE_${THOR_JOBU} step=$CH backend=thor $(date -u +%FT%TZ)\" | tee -a $THOR_X/THOR_MARKERS.txt"
pc_emit "ZZR10NT_ALL_DONE_${THOR_JOBU} step=$CH backend=thor"
pc_end
