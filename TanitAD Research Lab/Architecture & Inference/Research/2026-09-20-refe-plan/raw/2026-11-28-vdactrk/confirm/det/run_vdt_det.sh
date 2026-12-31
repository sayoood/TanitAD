#!/bin/bash
# VDAC-TRK CTRL-DET second pass (MM 2026-11-30). Card sec. 6: "Inference is deterministic, which CTRL-PLAN and a second pass assert."
# PRE-REGISTERED (written before any head exists): the second pass = the FIRST 2 LOGS of F:/vdactrk_run/plan/job_navtest.json in job order
# (2021.05.25.14.16.10_veh-35_00083_00485 79 tokens + 2021.05.25.14.16.10_veh-35_01100_01664 159 tokens = 238 tokens), same C1 ckpt, the same
# three heads, a fresh out-dir; assembled with the same tracker parts -> F:/vdactrk_run/nt_det.npz. PASS = vdt_read.py's CTRL-DET (`--dump2`):
# every dk_* and s_plan byte-equal on the matched tokens. Nothing else is chosen after seeing data.
# Order: wait CHAIN.DONE (exit 3 on CHAIN.FAILED) -> wait the HC40 hook's end (HC40_ALL.DONE or any HC40_*.FAILED; both take the GPU lock per log,
# so they run one after the other) -> dump (vdt_dump takes the GPU lock per log, own memgate) -> assemble. Markers: DET_DUMP.DONE, DET.DONE / DET.FAILED.
source E:/Projects/TanitAD-artifacts/vdactrk/chain/vdt_env.sh
set -u
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$RUN/DET.log"; }
M=$RUN/markers
J=E:/Projects/TanitAD-artifacts/vdactrk/confirm/det/job_det.json
fail() { echo "$1 $(date -u +%FT%TZ)" > $M/DET.FAILED; say "DET FAILED: $1"; exit 1; }
say "DET start pid $$"
until [ -f $M/CHAIN.DONE ]; do
  [ -f $M/CHAIN.FAILED ] && { say "CHAIN.FAILED seen: DET not run"; exit 3; }
  sleep 300
done
say "CHAIN.DONE seen; waiting for the HC40 hook to end"
until [ -f $M/HC40_ALL.DONE ] || ls $M/HC40_*.FAILED > /dev/null 2>&1; do sleep 300; done
say "HC40 hook ended: $(ls $M | grep HC40 | tr '\n' ' ')"
[ -f $J ] || fail "job $J missing"
if [ ! -f $M/DET_DUMP.DONE ]; then
  DZ=C:/Users/Admin/dz/DriveZero/DriveRL
  export DZ_ROOT=$DZ NUPLAN_DATA_ROOT=E:/Projects/TanitAD/data/nuplan NUPLAN_MAPS_ROOT=E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0 DRIVERL_EVAL_ROOT=$DZ DRIVERL_EVAL_NUPLAN_ROOT=$DZ/nuplan-devkit \
         DRIVERL_EVAL_CONFIG_PATH=$DZ/release/configs/driverl_teacher.yaml DRIVERL_EVAL_CHECKPOINT_PATH=$DZ/release/checkpoints/checkpoint_2400.pt \
         "PYTHONPATH=$DZ/nuplan-devkit;$DZ/src" REFE_SIM_HZ=10 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim TANITAD_REFE_PKG="$PKG"
  unset CUDA_VISIBLE_DEVICES
  say "DET dump start (2 logs, 238 tokens)"
  $PYD "$PKG/raw/2026-11-28-vdactrk/vdt_dump.py" --job $J --ckpt $C1 --expect-sha256 $C1SHA \
     --head s0=$RUN/train_s0/aux_drv.pt --head s1=$RUN/train_s1/aux_drv.pt --head shuf=$RUN/train_shuf/aux_drv.pt --out-dir $RUN/dump_nt_det --require-bit-identical --jobname vdactrk-det >> $RUN/logs/dump_nt_det.log 2>&1
  rc=$?
  [ $rc -eq 0 ] || fail "DET dump rc $rc: $(tail -2 $RUN/logs/dump_nt_det.log | tr '\n' ' ' | cut -c1-300)"
  date -u +%FT%TZ > $M/DET_DUMP.DONE; say "DET dump DONE"
fi
$PYD "$PKG/raw/2026-11-28-vdactrk/vdt_dump.py" --assemble $RUN/dump_nt_det --trk-glob "F:/vdactrk_trk_c1/full/trk_*of2_part*.npz" --assemble-out $RUN/nt_det.npz > $RUN/logs/assemble_det.log 2>&1 || fail "DET assemble failed: $(tail -1 $RUN/logs/assemble_det.log | cut -c1-300)"
date -u +%FT%TZ > $M/DET.DONE; say "DET DONE: $RUN/nt_det.npz ($(tail -1 $RUN/logs/assemble_det.log | cut -c1-200))"
