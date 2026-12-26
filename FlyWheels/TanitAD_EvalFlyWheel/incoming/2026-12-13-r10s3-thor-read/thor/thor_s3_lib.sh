# thor_s3_lib.sh -- SOURCE after thor_common.sh + thor_queue.sh + thor_prep3.sh. HAND-WRITTEN shared checks of the S3 runners (bash + grep + sha256sum only; no python start on a training box,
# except s3_reach, which is CPU and runs only in a LIVE run after the queue rule has been passed). DRY prints each plan / WOULD-REFUSE and writes nothing.
#   s3_card_sealed   the sealed PREREG_R10S3 text is in the kit and its sha256 file (written by the MM) matches                                       refuses ZZREFUSE_card_not_sealed
#   s3_run_finished  card sec. 6.3 C-RUN: the run was stopped by its OWN --stop-at-step K, as the SUPERVISOR now records it (stack/ops/sup_refcv7.sh, write_done_marker):
#                    summary.json done true AND final_step == K == the read step AND stop_at_step == K AND r10_stop.stopped_at_step == K AND r10_stop.steps == the argv's --steps
#                    AND a zerograd_gate record with status PASS; no ZEROGRAD_FAIL.json, no STOPPED.json. K is read from the run's OWN config.json argv, never typed here.
#                    Any other unfinished run (still training, a trainer-written done with no supervisor record, a PI-stopped run, a failed gate) is refused by name.
#   s3_d8e_check     D8(e): the arm's battery dir is a byte copy of the tree's recorded override, R8_BATTERY_CODE points at it, every file the override names exists
#   s3_reach         D8(c)/C-REACH: r10_reach.py --arm r10s3h|r10s3f on the BUILT model (CPU), an artifact assertion
#   s3_arm_prep      tp_pin, tp_tree, tp_batt, own config, tp_md5, s3_d8e_check, s3_reach  (the order of the first kit's runners)
s3_card_sealed() {
  [ -s "$THOR_CARD_SHA" ] && [ -s "$THOR_CARD" ] && [ "$(sha256sum "$THOR_CARD" 2>/dev/null | cut -c1-16)" = "$(cut -c1-16 "$THOR_CARD_SHA" 2>/dev/null)" ] \
    || refuse ZZREFUSE_card_not_sealed "$THOR_CARD vs $THOR_CARD_SHA (the MM copies the SEALED PREREG_R10S3 text and writes the sha256 file; a DRAFT card never reads)" 9
}
s3_argv_val() {   # <flag> -> the ONE value of that flag in the run's config.json argv ("" when absent or repeated); list form ["--f","N"] or "--f=N"
  # MM 4a3d05 2026-12-19 (D-S3-ARGVFIX-1): counted INSIDE the `"argv":[...]` list, never over the whole file. The trainer's config.json carries the
  # top-level `argv` (refc_v3_train.py:11865) AND `argv_effective` (both 241 tokens on nt-r10s3h-s0, MEASURED) plus a nested EMPTY
  # anchors.artifact_provenance.argv, so the whole-file count read every flag twice and refused the finished run as "zero or several times".
  # `"argv_effective":[` never matches `"argv":[`; a nested empty argv adds nothing; a flag repeated inside argv is still refused.
  # Same fix as stack/ops/r9e2_read/e2read_launch_k2dc02cl.sh item (h), 2026-11-22.
  local flat v
  flat=$(tr -d ' \n\r\t' < "$THOR_RUN/config.json" 2>/dev/null | grep -oE '"argv":\[[^]]*\]')
  v=$( { printf '%s' "$flat" | grep -oE "\"$1\",\"[0-9]+\"" | grep -oE '[0-9]+"$' | tr -d '"'; printf '%s' "$flat" | grep -oE "\"$1=[0-9]+\"" | grep -oE '[0-9]+'; } )
  [ "$(printf '%s\n' "$v" | grep -c .)" = 1 ] && echo "$v" || echo ""
}
# keys as sup_refcv7.sh:342-347 (json.dump, done/arm/final_step/steps_requested/stop_at_step/r10_stop/.../zerograd_gate) and r10_s3_run.py:269 (stopped_at_step, steps) write them; the top-level keys are anchored by their order (the zerograd record nests its own final_step); an out-of-order file is refused
s3_run_finished() {
  local S=$THOR_RUN/summary.json flat stop steps
  [ "${R10_ADMIT_STOPPED:-}" != 1 ] || refuse ZZREFUSE_admit_stopped_is_s2_only "R10_ADMIT_STOPPED is the S2 diagnostic opt-in (MM D10); an S3 read never takes it" 10
  [ ! -e "$THOR_RUN/STOPPED.json" ] || refuse ZZREFUSE_stopped_by_pi "$THOR_RUN/STOPPED.json exists (a PI-stopped run is not a finished S3 run)" 10
  [ ! -e "$THOR_RUN/ZEROGRAD_FAIL.json" ] || refuse ZZREFUSE_zerograd_fail "$THOR_RUN/ZEROGRAD_FAIL.json: the supervisor's gate failed; no read" 10
  grep -qE '"done": *true' "$S" 2>/dev/null || refuse ZZREFUSE_run_not_done "$S (the run has not finished: no done-marker)" 10
  stop=$(s3_argv_val --stop-at-step); steps=$(s3_argv_val --steps)
  case "$stop" in ''|*[!0-9]*) refuse ZZREFUSE_run_no_stop_step "$THOR_RUN/config.json argv names --stop-at-step zero or several times" 10;; esac
  case "$steps" in ''|*[!0-9]*) refuse ZZREFUSE_run_no_steps "$THOR_RUN/config.json argv names --steps zero or several times" 10;; esac
  [ "$stop" = "$THOR_STEP" ] || refuse ZZREFUSE_stop_not_the_read_step "the run's own --stop-at-step '$stop' != the read step $THOR_STEP (card sec. 2.3)" 10
  flat=$(tr -d ' \n\r\t' < "$S" 2>/dev/null)
  printf '%s' "$flat" | grep -qE "\"done\":true,\"arm\":\"[^\"]*\",\"final_step\":$stop," || refuse ZZREFUSE_run_not_final "$S final_step != its --stop-at-step $stop" 10
  printf '%s' "$flat" | grep -qE "\"final_step\":$stop,\"steps_requested\":[0-9]+,\"stop_at_step\":$stop," || refuse ZZREFUSE_run_not_final "$S carries no stop_at_step $stop (not written by the stop-aware supervisor)" 10
  printf '%s' "$flat" | grep -qE "\"r10_stop\":\{[^{}]*\"stopped_at_step\":$stop[,}]" || refuse ZZREFUSE_r10_stop_missing "$S has no r10_stop.stopped_at_step == $stop (the trainer's own stop record)" 10
  printf '%s' "$flat" | grep -qE "\"r10_stop\":\{[^{}]*\"steps\":$steps[,}]" || refuse ZZREFUSE_r10_stop_steps "$S r10_stop.steps != the argv's --steps $steps" 10
  printf '%s' "$flat" | grep -qE '"zerograd_gate":\{[^{}]*"status":"PASS"' || refuse ZZREFUSE_zerograd_not_pass "$S zerograd_gate record is absent or not PASS (C-ZG)" 10
  pc_need $THOR_RUN/zerograd_gate.json ZZREFUSE_missing_zerograd
  pc_need $THOR_RUN/metrics.jsonl ZZREFUSE_missing_metrics
}
s3_d8e_check() {
  local OVJ=$THOR_TREE/$THOR_OVERRIDE_REL BJ=$THOR_BATT/refcv8_eval_remap_devbox.json OVN OVF
  if [ $DRY = 1 ] && { [ ! -s "$OVJ" ] || [ "${TP_PLANNED:-0}" = 1 ]; }; then
    echo "DRY_ASSUME D8(e) (tree/battery dir planned above): $BJ byte-equal to $OVJ; R8_BATTERY_CODE=$THOR_BATT; every path the override json names exists (arm_eval_override_file)"; return 0
  fi
  [ -s "$OVJ" ] || refuse ZZREFUSE_arm_batt "the arm's recorded eval override '$OVJ' is missing in the tree" 10
  cmp -s "$BJ" "$OVJ" || refuse ZZREFUSE_arm_batt "$BJ is missing or not byte-equal to $OVJ" 10
  cmp -s "$THOR_BATT/r8_repoint.py" "$THOR_BATT_BASE/r8_repoint.py" || refuse ZZREFUSE_arm_batt "$THOR_BATT/r8_repoint.py differs from $THOR_BATT_BASE/r8_repoint.py" 10
  [ "${R8_BATTERY_CODE:-}" = "$THOR_BATT" ] || refuse ZZREFUSE_arm_batt "R8_BATTERY_CODE='${R8_BATTERY_CODE:-}' != $THOR_BATT" 10
  OVN=$(tr -d '\r\n' < "$OVJ" 2>/dev/null | grep -oE '"[^"]+" *: *"/[^"]+"' | sed -E 's/^"[^"]+" *: *"([^"]+)"$/\1/')   # bash-only: the absolute-path values of the flat JSON object
  [ -n "$OVN" ] || refuse ZZREFUSE_arm_eval_override_file "$OVJ is not a non-empty JSON object whose values are absolute paths" 10
  while IFS= read -r OVF; do OVF=${OVF%$'\r'}; [ -n "$OVF" ] || continue; [ -s "$OVF" ] || refuse ZZREFUSE_arm_eval_override_file "$OVF" 10; done <<< "$OVN"
}
s3_reach() {
  local CK=$THOR_RUN/ckpt_ema_${THOR_MD5_STEP:-$THOR_STEP}.pt R=$THOR_X/r10_reach_${THOR_SUB}.json
  pc_do "mkdir -p $THOR_X && cd $THOR_X && $PY $K/r10_reach.py --arm $THOR_JOB --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $THOR_TREE --out $R > $THOR_X/r10_reach_${THOR_SUB}.out 2>&1"
  if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\"verdict\": *\"PASS\"' $R   [else ZZREFUSE_lever_unreachable]"
  else grep -qE '"verdict": *"PASS"' $R 2>/dev/null || refuse ZZREFUSE_lever_unreachable "$R is not a PASS (see $THOR_X/r10_reach_${THOR_SUB}.out)" 10; fi
}
s3_arm_prep() {
  tp_pin
  tp_tree
  tp_batt
  [ -s "$CFG" ] || refuse ZZREFUSE_arm_config "$CFG (the arm's own run-dir config.json; never A1's bridge config)" 10
  tp_md5
  s3_d8e_check
  s3_reach
}
