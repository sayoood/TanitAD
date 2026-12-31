#!/bin/bash
[ "${DRY:-1}" = 1 ] || [ -s /home/nvidia/thor_cleanup_2026-12-24/GO_THOR_CLEAN_B.txt ] || { echo NO GO; exit 2; }
# Thor clean-up 2026-12-24, part B: NO COPY ELSEWHERE. Runs only with the PI's own go in /home/nvidia/thor_cleanup_2026-12-24/GO_THOR_CLEAN_B.txt
# Each folder is checked again: same number of files as at the checksum pass, nothing written since. Cannot be undone; can be recomputed.
LOG=/home/nvidia/r8ns/nt/DELETIONS_MM_2026-12-08.log; REF=/home/nvidia/hact/thor_files.start; DRY=${DRY:-1}; F=0
del() { local p="${1:?}" n="${2:?}" b="${3:?}"; case "$p" in /home/nvidia/*/*|/home/nvidia/gate_*|/home/nvidia/r8fix_cand) ;; *) echo "REFUSED $p"; return;; esac
  [ -e "$p" ] || { echo "absent $p"; return; }
  [ "$(find "$p" -type f | wc -l)" = "$n" ] || { echo "KEPT (file count changed) $p"; return; }
  [ -z "$(find "$p" -type f -newer $REF -print -quit)" ] || { echo "KEPT (written since) $p"; return; }
  if lsof +D "$p" >/dev/null 2>&1; then echo "KEPT (open) $p"; return; fi
  F=$((F+b)); [ "$DRY" = 0 ] || { echo "would delete $p $n files $b bytes"; return; }
  rm -r -- "${p:?}" && echo "$(date -u +%FT%TZ) MM-HAct rm $p $n files $b bytes: no copy elsewhere, PI go recorded in GO_THOR_CLEAN_B.txt" | tee -a $LOG; }
# B1: weights of start tests and failed starts
del '/home/nvidia/r8ns/mapft/runs/refcv8-mapft-smoke50/ckpt.pt' 1 404467712
del '/home/nvidia/r8ns/mapft/runs/refcv8-mapft-smoke50/model_ema.pt' 1 403214336
del '/home/nvidia/r8ns/nt/gate_a2ebcc5f3312_nt-r10s3h-s0/smoke/20261219T084519/ckpt.pt' 1 1620566016
del '/home/nvidia/r8ns/nt/gate_a2ebcc5f3312_nt-r10s3h-s0/smoke/20261219T084519/ckpt_100.pt' 1 405757952
del '/home/nvidia/r8ns/nt/gate_a2ebcc5f3312_nt-r10s3h-s0/smoke/20261219T084519/ckpt_ema_100.pt' 1 405712896
del '/home/nvidia/r8ns/nt/gate_a2ebcc5f3312_nt-r10s3h-s0/smoke/20261219T084519/model_ema.pt' 1 405712896
del '/home/nvidia/r8ns/nt/labels/a1_trainer_smoke/run_smoke/ckpt_0.pt' 1 403234816
del '/home/nvidia/r8ns/nt/labels/a1_trainer_smoke/run_smoke/ckpt_2.pt' 1 403234816
del '/home/nvidia/r8ns/nt/labels/a1_trainer_smoke/run_smoke/ckpt_ema_0.pt' 1 403197952
del '/home/nvidia/r8ns/nt/labels/a1_trainer_smoke/run_smoke/ckpt_ema_2.pt' 1 403197952
del '/home/nvidia/r8ns/nt/labels/a1_trainer_smoke/run_smoke/model_ema.pt' 1 403197952
del '/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/gate/smoke/20261218T131921/ckpt.pt' 1 453951488
del '/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/gate/smoke/20261218T131921/ckpt_mid.pt' 1 453947392
del '/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/gate/smoke/20261218T131921/probe_1/ckpt_ema_1.pt' 1 415846400
del '/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/gate/smoke/20261218T131921/probe_2/ckpt_ema_2.pt' 1 415846400
del '/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/gate/smoke/20261218T131921/probe_3/ckpt_ema_3.pt' 1 415846400
del '/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/smoke_runs/nt-r10rl-s0/ckpt.pt' 1 453955584
del '/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/smoke_runs/nt-r10rl-s0/probe_16/ckpt_ema_16.pt' 1 415846400
del '/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/smoke_runs/nt-r10rl-s0/probe_24/ckpt_ema_24.pt' 1 415846400
del '/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/smoke_runs/nt-r10rl-s0/probe_32/ckpt_ema_32.pt' 1 415846400
del '/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/smoke_runs/nt-r10rl-s0/probe_8/ckpt_ema_8.pt' 1 415846400
del '/home/nvidia/r8ns/r9c1/runs/r9c1-M1-smoke/ckpt.pt' 1 1074847744
del '/home/nvidia/r8ns/r9c1/runs/r9c1-M1-smoke/model_ema.pt' 1 268992512
del '/home/nvidia/r8ns/r9e1/gate_explore_r9e2_K0_e2b_23fbf8f/scratch/g_eval_trainer_state.pt' 1 403255296
del '/home/nvidia/r8ns/r9gram/scratch/rig_step0_banded.pt' 1 268828672
del '/home/nvidia/r8ns/r9gram/scratch/rig_step0_baseline8.pt' 1 268832768
del '/home/nvidia/r8ns/r9w/runs/refcv9-warm-smoke50/ckpt.pt' 1 653524992
del '/home/nvidia/r8ns/r9w/runs/refcv9-warm-smoke50/model_ema.pt' 1 403214336
del '/home/nvidia/refcv7_gate_fec3a0dccf/smoke/20260927T211913/ckpt.pt' 1 1172828160
del '/home/nvidia/refcv7_post/rl/smoke/identity/export.pt' 1 402706432
del '/home/nvidia/refcv8_ladder/W/dead_pre_A3_20261011T2025Z/arms/V0/run/ckpt.pt' 1 627949568
del '/home/nvidia/refcv8_ladder/gsdbg/k2/run/ckpt.pt' 1 627941376
del '/home/nvidia/refcv8_run/gate_bc2816862b8c/smoke/20261014T234404/model_ema.pt' 1 403214336
del '/home/nvidia/refcv8_run/gate_early_bc2816862b8c/scratch/g_eval_trainer_state.pt' 1 403255296
del '/home/nvidia/refcv8_run/gate_fb47a583763f/smoke/20261015T015729/model_ema.pt' 1 403214336
del '/home/nvidia/refcv8_run/runs/refcv8-r101-s0_gsmeasure/model_ema.pt' 1 403214336
del '/home/nvidia/refcv8_smoke/run/model_ema.pt' 1 403214336
del '/home/nvidia/refcv8_wpb/out_smoke_cpu/T2/heads.pt' 1 80994304
del '/home/nvidia/refcv8_wpb/out_smoke_cpu_c367/T2/heads.pt' 1 81002496
del '/home/nvidia/refcv8_wpb/out_smoke_cpu_c397c/T2/heads.pt' 1 80998400
# B2: intermediate caches of experiments finished in October
del '/home/nvidia/refcv8_r1/cache' 122 14276386816
del '/home/nvidia/refcv8_wpd/cache' 34 6568738816
del '/home/nvidia/bx_0252/full/shards' 96 6785531904
del '/home/nvidia/bx_0252/control/shards' 48 301629440
echo "TOTAL $F bytes DRY=$DRY"
