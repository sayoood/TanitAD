#!/bin/bash
# pod_nt.sh [--dry] <chosen_step> -- RUNBOOK_X2X3 steps 7-9 (X2: the ONE navtest read of A1 and of A0) on backend B_POD (ADDENDUM2 P3: every arm
# of a paired read is rolled AND scored on the pod):
#   1. A1 SMOKE20 (validation only; its numbers are never quoted)      GPU
#   2. A1 FULL (chosen EMA snapshot, arms R8_LEGAL + R8_LEGAL_s1)      GPU
#   3. A0 FULL (theta_DEC)                                             GPU
#   4. PRIOR_ha0p re-rolled on the pod: the bridge's model-free --derived arm, CPU only (the banked arm was a --derived output of the refcv8 read)
#   5. scoring on the pod CPU backend: A1, A0 (r8nt tags a1 / a0), floors STOP + CV + PRIOR_ha0p (tag pod); r8nt_score.py jobs -> thor_pool.py -> finalize
# Needs, placed by the MM and NEVER written by this script:  /workspace/r8ns/nt/AMENDMENT_ACK_X2X3.txt (non-empty; the launcher refuses FULL without it),
#   a1_md5.txt (see NOTES), all of S4, pod_ctrl.sh's ZZCTRL_ALL_PASS.
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_nt.sh <chosen_step> > /workspace/r8ns/nt/x2x3/pod_nt.out 2>&1 < /dev/null &
# Resume: each stage writes $X23/nt_stage/pod_nt.<stage>.done; a relaunch skips finished stages (a half-finished roll is redone).
# Markers: ZZREFUSE_<why> | ZZROLLED_<tag>_<mode> | ZZSCORED_r8nt_<tag>_<arm> | ZZFAIL_<stage> | ZZNT_ALL_DONE.   Assertions are on artifacts, never on an rc.
set -u
RUNNER=pod_nt
. /workspace/r8ns/x2x3kit/pod_common.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
CH=${1:-}
if [ -z "$CH" ] && [ $DRY = 1 ]; then CH=12478; echo "DRY: no <chosen_step> given, printing with 12478 (the real run REFUSES without one)"; fi
case "$CH" in 1560|3120|6239|9359|12478) ;; *) refuse ZZREFUSE_bad_chosen_step "'$CH'" 9;; esac
echo "pod_nt start $(date -u +%FT%TZ) host=$(hostname) chosen=$CH dry=$DRY"
pc_shim
grep -q ZZCTRL_ALL_PASS $X23/pod_ctrl.out 2>/dev/null || refuse ZZREFUSE_controls_not_passed "$X23/pod_ctrl.out has no ZZCTRL_ALL_PASS (navtest is read only after K0, K5, K6, K7: PREREG 5/8)" 9
CK=$A1RUN/ckpt_ema_$CH.pt
MD5L=$PK/a1_md5.txt
[ -s $MD5L ] || refuse ZZREFUSE_no_md5_list "$MD5L (md5 of the A1 checkpoints as Thor reads them; pod_sel.sh needs it too)" 10
MD5=""
if [ -s $MD5L ]; then
  MD5=$(grep "ckpt_ema_$CH.pt" $MD5L | cut -c1-32)
  [ ${#MD5} = 32 ] || refuse ZZREFUSE_md5_not_in_list "ckpt_ema_$CH.pt not in $MD5L" 10
else MD5=0000000000000000000000000000dry0; fi
[ -s $NTD/AMENDMENT_ACK_X2X3.txt ] || refuse ZZREFUSE_no_go_ack "$NTD/AMENDMENT_ACK_X2X3.txt (MM writes it; never this script)" 10
for f in $PREP/shard_k0of4.json $PREP/shard_k1of4.json $PREP/shard_k2of4.json $PREP/shard_k3of4.json $X/controls/STOP_navtest.csv \
         $NX/r8nt_score.py /home/nvidia/navsim-thor/code/thor/thor_pool.py /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py \
         $NX/score_navtest8_thor.py $C/thor/r8ns_bridge_wrap.py $NT/nsexp/w3_navtest_v1 $NT/nsdata/maps $NT/nsdata/openscene $THETA_DEC $R8_EMA \
         $PY /home/nvidia/venvs/navsim-cpu/bin/python; do
  pc_need "$f" ZZREFUSE_missing_input
done
pc_gpu_info
pc_do "mkdir -p $X23/navtest"

# ---- 1. A1 SMOKE20 on the launcher path (validation only) -----------------------------------------------------------------------------
if stage_done a1smoke; then echo "SKIP a1smoke"; else pc_roll_nt a1 $CK $MD5 none SMOKE20; stage_mark a1smoke; fi
# ---- 2. A1 FULL (the registered chosen snapshot) ----------------------------------------------------------------------------------------
if stage_done a1full; then echo "SKIP a1full"; else pc_roll_nt a1 $CK $MD5 none FULL; stage_mark a1full; fi
# ---- 3. A0 FULL (theta_DEC) -----------------------------------------------------------------------------------------------------------------
if stage_done a0full; then echo "SKIP a0full"; else pc_roll_nt a0 $THETA_DEC $THETA_DEC_MD5 none FULL; stage_mark a0full; fi

# ---- 4. PRIOR_ha0p on the pod: model-free (kinematic prior on the SAME declared window), CPU, no GPU, no lock --------------------------------
# The banked r8nt_s48852e_PRIOR_ha0p was written by run_bridge8 --derived inside the refcv8 read (r8nt_navtest_read_LAUNCH.sh).  The kit launcher
# passes no --derived, so this stage makes the same bridge call with the arm list EMPTY: the checkpoint is only loaded (CPU), never run, and
# the rows come out of prior_model_free(ego_history_poses(declare8(...))) -- independent of the weights.  (NOTES F3)
if stage_done prior; then echo "SKIP prior"; else
  PR=$X23/navtest/prior
  pc_do "mkdir -p $PR"
  pc_do "cd $PR && nice -n 19 env CUDA_VISIBLE_DEVICES=-1 $PY $T/r8ns_bridge_wrap.py $P/code -- --split navtest --arms '' --inputs $NT_INP --bank1 $NT_BANK --bank1-kind navtest --logs-root $NT_LOGS --road-plane $ROAD --ckpt $R8_EMA --config $CFG --ckpt-md5 $R8_EMA_MD5 --label RESULT-PRIOR_ha0p-model-free-B_POD --device cpu --precision auto --threads 2 --out $PR/bridge_navtest --derived > $PR/bridge_navtest.log 2>&1"
  M=$PR/bridge_navtest/seam_PRIOR_ha0p.manifest.json
  pc_assert_grep '"n_rows": *12146' $M ZZFAIL_prior_rows
  pc_assert_grep '"partial": *false' $M ZZFAIL_prior_partial
  pc_assert_grep '"n_missing": *0' $M ZZFAIL_prior_missing
  pc_emit ZZROLLED_prior_ha0p; stage_mark prior
fi

# ---- 5. scoring (CPU): A1, A0, then the floors.  One pool, <= POD_MAXJOBS scorers (default 3). ------------------------------------------
pc_score_all \
  "a1|a1|R8_LEGAL=$X23/navtest/a1/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/a1/bridge_navtest/seam_R8_LEGAL_s1.npz" \
  "a0|a0|R8_LEGAL=$X23/navtest/a0/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/a0/bridge_navtest/seam_R8_LEGAL_s1.npz" \
  "floors|pod|STOP=STOP|CV=CV|PRIOR_ha0p=$X23/navtest/prior/bridge_navtest/seam_PRIOR_ha0p.npz"
pc_emit "ZZNT_ALL_DONE $(date -u +%FT%TZ)"
pc_end
