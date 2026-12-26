#!/bin/bash
# thor_paths_check.sh -- READ-ONLY probe on Thor (ls/stat/df/ps; no python, no GPU): does every input of the three reads resolve? OK / MISSING / EXPECTED-ABSENT per path, never writes.
#   bash thor_paths_check.sh
R=/home/nvidia/r8ns; NTD=$R/nt; bad=0
chk() { if [ -e "$1" ]; then echo "OK      $(stat -c %s "$1" 2>/dev/null) $1"; else echo "MISSING         $1"; bad=$((bad+1)); fi; }
exp() { [ -e "$1" ] && echo "PRESENT $1" || echo "EXPECTED-ABSENT-NOW $1"; }
for f in $R/nt/r10read_kit/x2x3/x2x3_env.sh /home/nvidia/refcv7_post/thor_gpu.lock /home/nvidia/venvs/tanitad-train/bin/python /home/nvidia/venvs/navsim-cpu/bin/python /usr/bin/python3 \
  $R/navtest/inputs/navtest_inputs.json.gz $R/navtest/frame_bank/index.json $R/navtest/nsexp/w3_navtest_v1 $R/navtest_read/prep/G1_CHECK.json $R/navtest_read/prep/smoke20_tokens.json \
  $R/navtest_read/controls/STOP_navtest.csv $R/code/navtest_read/r8nt_score.py $R/code/thor/r8ns_bridge_wrap.py $R/code/thor/r8ns_cuda_controls.py $R/code/tree/TREE_COMMIT.txt $R/code/batt/r8_repoint.py \
  $R/ckpt/config.json /home/nvidia/navsim-thor/code/thor/thor_pool.py /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py \
  $NTD/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt $NTD/runs/nt-a1x-cont-s0/summary.json $NTD/runs/nt-r10wps-s0/ckpt_ema_21837.pt $NTD/runs/nt-r10wps-s0/STOPPED.json \
  $NTD/runs/nt-r10wps-s0/zerograd_gate_stopped.json $NTD/runs/nt-r10bev-s0/config.json $NTD/runs/nt-r10bev-s0/metrics.jsonl $NTD/runs.d/nt-r10bev-s0.env $NTD/runs.d/nt-r10wps-s0.env.stopped_20261211 \
  $R/nt/r10read_kit/trees/r10bev_3201be5ce256.tar.gz $R/nt/r10read_kit/trees/r10wps_36e701cab852.tar.gz; do chk $f; done
for p in $NTD/runs/nt-r10bev-s0/ckpt_ema_21837.pt $NTD/runs/nt-r10bev-s0/summary.json $NTD/runs/nt-r10bev-s0/zerograd_gate.json $NTD/AMENDMENT_ACK_THOR_A1XC.txt $NTD/AMENDMENT_ACK_THOR_R10BEV.txt \
  $NTD/AMENDMENT_ACK_THOR_R10WPS.txt $NTD/thor_read; do exp $p; done
echo "FREE_GB_ROOT $(df -BG --output=avail / | tail -1 | tr -dc 0-9)  (the launcher refuses below 15)"
echo "GPU_COMPUTE_APPS $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)"
echo "ZZPATHS_DONE missing=$bad"
