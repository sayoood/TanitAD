#!/bin/bash
# pod_a1xc_nt.sh <chosen_step> [--dry] -- the ONE navtest read of the chosen A1X-C snapshot on B_POD (Amendment 2 "Navtest read and outcome").
#   1. SMOKE20 on the launcher path (validation only, never quoted)   GPU
#   2. FULL: arms R8_LEGAL + R8_LEGAL_s1, 12,146 tokens                GPU
#   3. scoring on the pod CPU (tag xc)                                 CPU
# A0, A1, STOP, PRIOR_ha0p and CV are NOT re-run: A1's banked B_POD reads of the SAME 12,146 tokens are the partners (same backend, MEASURED).
# Needs, placed by the MM and never written here: /workspace/r8ns/nt/AMENDMENT_ACK_A1XC.txt, ZZCTRL_ALL_PASS in pod_a1xc_ctrl.out, a1xc_md5.txt.
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_a1xc_nt bash /workspace/r8ns/x2x3kit/a1xc/pod_a1xc_nt.sh <step> > /workspace/r8ns/nt/x4c/pod_a1xc_nt.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> | ZZROLLED_xc_<mode> | ZZSCORED_r8nt_xc_<arm> | ZZFAIL_<stage> | ZZNT_ALL_DONE
set -u
RUNNER=pod_a1xc_nt
. /workspace/r8ns/x2x3kit/a1xc/pod_common_a1xc.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
CH=${1:-}
[ -z "$CH" ] && [ $DRY = 1 ] && { CH=24956; echo "DRY: no step given, printing with 24956"; }
case "$CH" in 15598|18717|21837|24956) ;; *) refuse ZZREFUSE_bad_chosen_step "'$CH'" 9;; esac
echo "pod_a1xc_nt start $(date -u +%FT%TZ) chosen=$CH dry=$DRY"
pc_shim
grep -q ZZCTRL_ALL_PASS $X23/pod_a1xc_ctrl.out 2>/dev/null || refuse ZZREFUSE_controls_not_passed "$X23/pod_a1xc_ctrl.out has no ZZCTRL_ALL_PASS" 9
CK=$A1XRUN/ckpt_ema_$CH.pt; MD5L=$K/a1xc_md5.txt
[ -s $MD5L ] || refuse ZZREFUSE_no_md5_list "$MD5L" 10
MD5=""; [ -s $MD5L ] && MD5=$(grep "ckpt_ema_$CH.pt" $MD5L | cut -c1-32) || MD5=0000000000000000000000000000dry0
[ ${#MD5} = 32 ] || refuse ZZREFUSE_md5_not_in_list "ckpt_ema_$CH.pt" 10
[ -s $NTD/AMENDMENT_ACK_A1XC.txt ] || refuse ZZREFUSE_no_go_ack "$NTD/AMENDMENT_ACK_A1XC.txt (MM writes it; never this script)" 10
for f in $PREP/shard_k0of4.json $PREP/shard_k1of4.json $PREP/shard_k2of4.json $PREP/shard_k3of4.json $X/controls/STOP_navtest.csv \
         $NX/r8nt_score.py /home/nvidia/navsim-thor/code/thor/thor_pool.py /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py \
         $NX/score_navtest8_thor.py $C/thor/r8ns_bridge_wrap.py $NT/nsexp/w3_navtest_v1 $NT/nsdata/maps $NT/nsdata/openscene $CK $PY /home/nvidia/venvs/navsim-cpu/bin/python; do
  pc_need "$f" ZZREFUSE_missing_input
done
pc_gpu_info; pc_do "mkdir -p $X23/navtest"
if stage_done smoke; then echo "SKIP smoke"; else pc_roll_nt xc $CK $MD5 none SMOKE20; stage_mark smoke; fi
if stage_done full; then echo "SKIP full"; else pc_roll_nt xc $CK $MD5 none FULL; stage_mark full; fi
pc_score_all "xc|xc|R8_LEGAL=$X23/navtest/xc/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/xc/bridge_navtest/seam_R8_LEGAL_s1.npz"
pc_emit "ZZNT_ALL_DONE $(date -u +%FT%TZ)"
pc_end
