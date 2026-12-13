#!/bin/bash
# thor_a1xc_nt.sh [--dry] -- JOB 1: the SAME-BACKEND comparator. A1X-C's step-21,837 EMA (the step its sealed selection chose, MM D1+D2) re-rolled and scored ON THOR, both inference seeds.
# Ported from the pod kit's pod_a1xc_nt.sh. Same recipe as A1X-C's sealed pod read: A1's BRIDGE config ($R/ckpt/config.json), the old code tree fb47a583 ($C/tree), arms R8_LEGAL + R8_LEGAL_s1, the
# same 12,146 tokens, tag xc. Order inside: refusals -> queue wait -> SMOKE20 (validation only) -> FULL -> scoring on the Thor CPU -> marker.
#   cd $THOR_ROOT/a1xc; nohup setsid bash $THOR_KIT/thor_a1xc_nt.sh > thor_a1xc_nt.out 2>&1 < /dev/null &        (or through thor_run_queue.sh)
# Needs, placed by the MM and never written here: $THOR_ACK_A1XC. DROPPED vs the pod: ZZCTRL_ALL_PASS (the pod re-scored A1's backend controls; Thor is the backend those controls came from) and K0-POD
# (the launcher runs K0/KD on CUDA itself at every roll: cuda_controls.json).  Markers: ZZREFUSE_<why> | ZZROLLED_xc_<mode> | ZZSCORED_r8nt_xc_<arm> | ZZFAIL_<stage> | ZZNT_ALL_DONE chosen=21837
set -u
export THOR_JOB=a1xc; RUNNER=thor_a1xc_nt
. "${THOR_KIT:-/home/nvidia/r8ns/nt/r10read_kit}/thor_common.sh"
. $K/thor_queue.sh; . $K/thor_prep.sh
pc_args "$@"
echo "thor_a1xc_nt start $(date -u +%FT%TZ) step=$THOR_STEP dry=$DRY"
tq_trainer_check
[ -s $THOR_ACK ] || refuse ZZREFUSE_no_go_ack "$THOR_ACK (the MM writes it with the PI's go; this script never does)" 10
pc_shim
A1S=$A1XC_RUN/summary.json
grep -qE '"done": *true' $A1S 2>/dev/null || refuse ZZREFUSE_run_not_done "$A1S" 10
grep -qE '"final_step": *24956' $A1S 2>/dev/null || refuse ZZREFUSE_run_not_final "$A1S final_step != 24956" 10
CK=$A1XC_RUN/ckpt_ema_$THOR_STEP.pt
for f in $PREP/shard_k0of4.json $PREP/shard_k1of4.json $PREP/shard_k2of4.json $PREP/shard_k3of4.json $X/controls/STOP_navtest.csv \
         $NX/r8nt_score.py /home/nvidia/navsim-thor/code/thor/thor_pool.py /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py \
         $NX/score_navtest8_thor.py $C/thor/r8ns_bridge_wrap.py $NT/nsexp/w3_navtest_v1 $NT/nsdata/maps $NT/nsdata/openscene $CK $PY /home/nvidia/venvs/navsim-cpu/bin/python; do
  pc_need "$f" ZZREFUSE_missing_input
done
tp_md5; MD5=$THOR_CKPT_MD5
tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check
pc_gpu_info; pc_do "mkdir -p $X23/navtest"
if stage_done smoke; then echo "SKIP smoke"; else pc_roll_nt xc $CK $MD5 none SMOKE20; stage_mark smoke; fi
if stage_done full; then echo "SKIP full"; else pc_roll_nt xc $CK $MD5 none FULL; stage_mark full; fi
pc_score_all "xc|xc|R8_LEGAL=$X23/navtest/xc/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/xc/bridge_navtest/seam_R8_LEGAL_s1.npz"
pc_do "echo \"ZZNT_ALL_DONE chosen=$THOR_STEP backend=thor $(date -u +%FT%TZ)\" | tee -a $THOR_X/THOR_MARKERS.txt"
pc_emit "ZZNT_ALL_DONE chosen=$THOR_STEP backend=thor"
pc_end
