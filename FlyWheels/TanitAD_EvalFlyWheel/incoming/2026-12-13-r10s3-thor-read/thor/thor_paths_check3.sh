#!/bin/bash
# thor_paths_check3.sh -- READ-ONLY probe on Thor (ls/stat/df; no python, no GPU, writes nothing): does every input of the S3 reads resolve? OK / MISSING / EXPECTED-ABSENT per path.
#   bash thor_paths_check3.sh        (the S3 runs, their go files, the sealed texts and the pinned trees are EXPECTED-ABSENT until the MM and the trainings have produced them)
R=/home/nvidia/r8ns; NTD=$R/nt; KIT=${THOR_KIT:-$NTD/thor_kit3}; bad=0
chk() { if [ -e "$1" ]; then echo "OK      $(stat -c %s "$1" 2>/dev/null) $1"; else echo "MISSING         $1"; bad=$((bad+1)); fi; }
exp() { [ -e "$1" ] && echo "PRESENT $1" || echo "EXPECTED-ABSENT-NOW $1"; }
for f in $KIT/x2x3/x2x3_env.sh /home/nvidia/refcv7_post/thor_gpu.lock /home/nvidia/venvs/tanitad-train/bin/python /home/nvidia/venvs/navsim-cpu/bin/python /usr/bin/python3 \
  $R/navtest/inputs/navtest_inputs.json.gz $R/navtest/frame_bank/index.json $R/navtest_read/prep/G1_CHECK.json $R/navtest_read/prep/smoke20_tokens.json $R/navtest_read/controls/STOP_navtest.csv \
  $R/code/navtest_read/r8nt_score.py $R/code/thor/r8ns_bridge_wrap.py $R/code/thor/r8ns_cuda_controls.py $R/code/batt/r8_repoint.py $R/ckpt/config.json \
  $R/navtrain/NAVTRAIN_SAMPLE_TOKENS.json $R/navtrain/inputs/navtrain_sample_inputs.json.gz $R/navtrain/frame_bank/index.json $R/navtrain/navtrain_cache_score.py \
  $R/navtrain/nsexp/r8sel_navtrain/metric_cache_navtrain_sample /home/nvidia/navsim-thor/code/thor/thor_pool.py /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py \
  $NTD/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt $NTD/runs/nt-a1x-cont-s0/summary.json; do chk $f; done
for f in thor_common.sh thor_queue.sh thor_prep3.sh thor_s3_lib.sh thor_env.sh s3_pins.env thor_navtest_read.sh thor_s3_navtest_read.sh thor_s3_nt.sh thor_s3_eq.sh thor_s3_eqhf.sh thor_s3_sample.sh \
  thor_s3_d1.sh thor_s3_mech.sh thor_s3_roll_sample.sh thor_s3_score_sample.sh thor_run_queue3.sh r10_reach.py eq_a1xc.py r10_s3_tgpseam.py x2x3/x3_identity_check.py xtac/PREREG_XTAC.md \
  xtac/code/tac_probe.py xtac/code/build_xtac_gt.py xtac/code/xtac_read.py 2026-12-02-nt-a1-navtest-read/code/x2_read.py 2026-12-02-nt-a1-navtest-read/code/nt_decide_rules.py xtac/navsim_bars8.py xtac/paired_families_navsim.py; do chk $KIT/$f; done
for l in h f; do for s in 0 1; do
  exp $NTD/runs/nt-r10s3$l-s$s/summary.json; exp $NTD/runs/nt-r10s3$l-s$s/ckpt_ema_21837.pt; exp $NTD/runs/nt-r10s3$l-s$s/ckpt_ema_18717.pt; exp $NTD/runs/nt-r10s3$l-s$s/config.json
  exp $NTD/runs.d/nt-r10s3$l-s$s.env; exp $NTD/AMENDMENT_ACK_THOR_R10S3$(echo $l | tr a-z A-Z)_S$s.txt
done; done
for p in $NTD/AMENDMENT_ACK_THOR_R10S3MECH.txt $NTD/AMENDMENT_ACK_THOR_R10S3SAMPLE.txt $KIT/s3/PREREG_R10S3.md $KIT/s3/PREREG_R10S3.sha256.txt $KIT/xtac/PREREG_XTAC_AMENDMENT4.md \
  $KIT/xtac/PREREG_XTAC_AMENDMENT4.sha256.txt $NTD/thor_read/a1xc/THOR_MARKERS.txt $NTD/thor_read; do exp $p; done
echo "TREES (expected-absent until the MM packs them: dev/thor_tree_pack.sh <arm> <commit40> <outdir>): $(ls $KIT/trees 2>/dev/null | wc -l) files in $KIT/trees"
echo "FREE_GB_ROOT $(df -BG --output=avail / | tail -1 | tr -dc 0-9)  (the launchers refuse below 15)"
echo "GPU_COMPUTE_APPS $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)"
echo "ZZPATHS_DONE missing=$bad"
