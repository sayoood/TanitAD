#!/bin/bash
# thor_paths_check2.sh -- READ-ONLY probe on Thor (ls/stat/df/ps; no python, no GPU, no hashing of big files): does every input of the two SAMPLE reads resolve? OK / MISSING / EXPECTED-ABSENT per path, never writes.
#   bash thor_paths_check2.sh
R=${R_OVERRIDE:-/home/nvidia/r8ns}; NTD=$R/nt; N=$R/navtrain; bad=0
chk() { if [ -e "$1" ]; then echo "OK      $(stat -c %s "$1" 2>/dev/null) $1"; else echo "MISSING         $1"; bad=$((bad+1)); fi; }
exp() { [ -e "$1" ] && echo "PRESENT $1" || echo "EXPECTED-ABSENT-NOW $1"; }
for f in $R/nt/thor_kit2/x2x3/x2x3_env.sh /home/nvidia/refcv7_post/thor_gpu.lock /home/nvidia/venvs/tanitad-train/bin/python /home/nvidia/venvs/navsim-cpu/bin/python /usr/bin/python3 \
  $N/NAVTRAIN_SAMPLE_TOKENS.json $N/inputs/navtrain_sample_inputs.json.gz $N/frame_bank/index.json $N/navsim_logs/trainval $N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample $N/nsdata/openscene $N/nsdata/maps \
  $R/code/navtrain/navtrain_cache_score.py $R/code/thor/r8ns_bridge_wrap.py $R/code/thor/r8ns_cuda_controls.py $R/code/tree/TREE_COMMIT.txt $R/code/tree/taniteval/adapters/navsim_ci.py $R/code/batt/r8_repoint.py \
  $NTD/thor_kit2/xtac/navsim_bars8.py $R/ckpt/config.json \
  /home/nvidia/navsim-thor/src/navsim-v11 /home/nvidia/navsim-thor/code/stubs /home/nvidia/navsim-thor/src/nuplan-devkit/nuplan/planning/simulation/planner/ml_planner/transform_utils.py \
  $NTD/r10_code/navsim_pdm_targets.py $NTD/r10_code/navsim_dac.py \
  $NTD/runs/nt-a1-s0/ckpt_ema_12478.pt $NTD/runs/nt-r10scr-s0/ckpt_ema_21837.pt $NTD/runs/nt-r10scr-s0/config.json $NTD/runs.d/nt-r10scr-s0.env \
  $NTD/thor_kit2/trees/scrrw_3ef9b2a93ecb.tar.gz $NTD/thor_kit2/trees/scrrw_3ef9b2a93ecb.tar.gz.sha256 $NTD/thor_kit2/blobs/scrrw_tree_blobs.tsv $NTD/thor_kit2/blobs/scrrw_attr_tree_sha256.tsv; do chk $f; done
for p in $NTD/AMENDMENT_ACK_THOR_XTAC.txt $NTD/GO_SCRRW.txt $NTD/thor_read/xtac $NTD/thor_read/scrrw $R/code/tree_r10_r10scr_3ef9b2a93ecb_attr $R/code/batt_r10_r10scr_3ef9b2a93ecb; do exp $p; done
echo "FREE_GB_ROOT $(df -BG --output=avail / | tail -1 | tr -dc 0-9)  (the runners refuse below 15)"
echo "GPU_COMPUTE_APPS $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)"
echo "ZZPATHS2_DONE missing=$bad"
