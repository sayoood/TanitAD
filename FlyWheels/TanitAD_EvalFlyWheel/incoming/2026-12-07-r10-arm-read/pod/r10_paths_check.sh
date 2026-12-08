#!/bin/bash
# r10_paths_check.sh -- READ-ONLY probe: does every input the R10 arm read needs resolve? Prints OK / MISSING per path, never writes.
#   WHERE=pod|thor ARM=r10bev bash -c "$(cat r10_paths_check.sh)"      (pod: bash pod.sh "...", thor: ssh -n <host> "...")
W=${WHERE:-${1:-}}; ARM=${ARM:-r10bev}
bad=0
chk() { if [ -e "$1" ]; then echo "OK      $(stat -c %s "$1" 2>/dev/null) $1"; else echo "MISSING         $1"; bad=$((bad+1)); fi; }
case "$W" in
pod)
  N=/workspace/r8ns; KIT=$N/x2x3kit; NTD=$N/nt
  for f in $KIT/pod_gpu_stage.sh $KIT/x2x3/x2x3_env.sh $NTD/x2x3/pod_k0.out $NTD/x4c/pod_a1xc_nt.out $NTD/x4c/navtest/xc/scores_navtest $NTD/x4c/navtest/xc/bridge_navtest \
     $N/navtest/inputs/navtest_inputs.json.gz $N/navtest/frame_bank/index.json $N/navtest/nsexp/w3_navtest_v1 $N/navtest_read/prep/G1_CHECK.json $N/navtest_read/prep/smoke20_tokens.json \
     $N/navtest_read/controls/STOP_navtest.csv $N/code/navtest_read/r8nt_score.py $N/ckpt/config.json $N/syspy/bin/python3 /workspace/navsim-thor/code/thor/thor_pool.py /workspace/locks/gpu.lock; do chk $f; done
  for p in $NTD/AMENDMENT_ACK_A1XC.txt $NTD/runs/nt-$ARM-s0 $KIT/r10 $NTD/AMENDMENT_ACK_R10READ_$(echo $ARM | tr a-z A-Z).txt; do
    [ -e $p ] && echo "PRESENT $p" || echo "ABSENT-EXPECTED-BEFORE-SHIPPING $p"; done
  echo "FREE_GB_ROOT $(df -BG --output=avail / | tail -1 | tr -dc 0-9)"; [ -e /workspace/locks/PRIORITY_refcv9 ] && echo "PRIORITY_refcv9 PRESENT" || echo "PRIORITY_refcv9 absent"
  echo "GPU_COMPUTE_APPS $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)";;
thor)
  R=/home/nvidia/r8ns/nt/runs/nt-$ARM-s0
  for s in 15598 18717 21837 24956; do chk $R/ckpt_ema_$s.pt; done
  for f in $R/metrics.jsonl $R/config.json $R/summary.json $R/zerograd_gate.json /home/nvidia/r8ns/podxfer/xfer_stream.sh /home/nvidia/r8ns/podxfer/items.tsv; do chk $f; done
  grep -q '"done": true' $R/summary.json 2>/dev/null && echo "OK summary done:true" || echo "NOT-DONE-YET summary (expected while the arm trains)"
  echo "FREE_GB_ROOT $(df -BG --output=avail / | tail -1 | tr -dc 0-9)";;
*) echo "usage: WHERE=pod|thor [ARM=r10bev]"; exit 2;;
esac
echo "ZZPATHS_DONE where=$W arm=$ARM missing=$bad"
