#!/bin/bash
# a1xc_paths_check.sh <pod|thor|dev> -- READ-ONLY probe: does every input the A1X-C read needs resolve? Prints OK/MISSING per path, never writes.
#   pod : bash pod.sh "$(cat a1xc_paths_check.sh)" pod        thor: ssh -n tanitad-thor "$(cat a1xc_paths_check.sh)" thor   (args via env: use WHERE=...)
# Run as:  WHERE=pod bash -c "$(cat a1xc_paths_check.sh)"   (the script reads $WHERE; $1 is accepted too)
W=${WHERE:-${1:-}}
bad=0
chk() { if [ -e "$1" ]; then echo "OK      $(stat -c %s "$1" 2>/dev/null) $1"; else echo "MISSING         $1"; bad=$((bad+1)); fi; }
case "$W" in
pod)
  N=/workspace/r8ns; X=$N/nt/x2x3; KIT=$N/x2x3kit
  for f in $N/nt/AMENDMENT_ACK_X2X3.txt $X/pod_k0.out $X/sample/scores/r8sel_pod_STOP/r8sel_pod_STOP.csv $X/sample/scores/r8sel_ema12478_R8_LEGAL/r8sel_ema12478_R8_LEGAL.csv \
     $N/nt/runs/nt-a1-s0/ckpt_ema_12478.pt $N/navtrain_sel/wiseft/ckpt_mod2/ckpt_wiseft_mod2_DEC.pt $N/navtrain/NAVTRAIN_SAMPLE_TOKENS.json $N/navtrain/inputs/navtrain_sample_inputs.json.gz \
     $N/navtrain/frame_bank $N/navtrain/nsexp/r8sel_navtrain $N/navtest/inputs/navtest_inputs.json.gz $N/navtest/frame_bank/index.json $N/navtest/nsexp/w3_navtest_v1 \
     $N/navtest_read/prep/G1_CHECK.json $N/navtest_read/prep/smoke20_tokens.json $N/navtest_read/controls/STOP_navtest.csv $N/code/navtest_read/r8nt_score.py $N/nt/launch_tree \
     $N/ckpt/config.json $KIT/pod_gpu_stage.sh $KIT/pod_k5_check.py $KIT/wrong_token_wrap.py $KIT/x2x3/x2x3_env.sh $KIT/x2x3/nt_controls.py $KIT/x2x3/nt_k6.py $KIT/x2x3/nt_common.py \
     $N/syspy/bin/python3 /workspace/navsim-thor/code/thor/thor_pool.py /workspace/locks/gpu.lock; do chk $f; done
  for p in $N/nt/runs/nt-a1x-cont-s0 $KIT/a1xc; do [ -e $p ] && echo "PRESENT (not yet shipped is expected before the transfer) $p" || echo "ABSENT-EXPECTED $p"; done
  echo "FREE_GB_ROOT $(df -BG --output=avail / | tail -1 | tr -dc 0-9)"; [ -e /workspace/locks/PRIORITY_refcv9 ] && echo "PRIORITY_refcv9 PRESENT" || echo "PRIORITY_refcv9 absent"
  echo "GPU_COMPUTE_APPS $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)";;
thor)
  R=/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0
  for s in 15598 18717 21837 24956; do chk $R/ckpt_ema_$s.pt; chk $R/ckpt_$s.pt; done
  for f in $R/metrics.jsonl $R/config.json $R/summary.json $R/zerograd_gate.json /home/nvidia/r8ns/nt/a1x_r3.json /home/nvidia/r8ns/nt/a1x_stage_record.json \
     /home/nvidia/r8ns/podxfer/xfer_stream.sh /home/nvidia/r8ns/podxfer/items.tsv; do chk $f; done
  grep -q '"done": true' $R/summary.json && echo "OK summary done:true" || { echo "NOT-DONE summary"; bad=$((bad+1)); }
  echo "FREE_GB_ROOT $(df -BG --output=avail / | tail -1 | tr -dc 0-9)";;
dev)
  M=E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns
  for f in $M/navtest/inputs/navtest_inputs.json.gz $M/nt/x2x3/navtest/a1/scores_navtest/r8nt_a1_R8_LEGAL/r8nt_a1_R8_LEGAL.csv $M/nt/x2x3/navtest/a1/scores_navtest/r8nt_a1_R8_LEGAL_s1/r8nt_a1_R8_LEGAL_s1.csv \
     $M/nt/x2x3/navtest/a0/scores_navtest/r8nt_a0_R8_LEGAL/r8nt_a0_R8_LEGAL.csv $M/nt/x2x3/navtest/a0/scores_navtest/r8nt_a0_R8_LEGAL_s1/r8nt_a0_R8_LEGAL_s1.csv \
     $M/nt/x2x3/navtest/a1/bridge_navtest/seam_R8_LEGAL.npz $M/nt/x2x3/navtest/a0/bridge_navtest/seam_R8_LEGAL.npz $M/nt/x2x3/navtest/prior/bridge_navtest/seam_PRIOR_ha0p.npz; do chk $f; done;;
*) echo "usage: WHERE=pod|thor|dev"; exit 2;;
esac
echo "ZZPATHS_DONE where=$W missing=$bad"
