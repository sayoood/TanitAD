#!/bin/bash
# MM 2026-11-30: REHEARSAL of the VDAC-TRK chain's step 3 (navtest dump) and step 3b (assemble + verify_nt) BEFORE the chain reaches them,
# under the REAL interpreter ($PYD = driverl-eval), the REAL tip export ($PKG), C1, the REAL trained s0 head (F:/vdactrk_run/train_s0/aux_drv.pt,
# 10,000 updates, ZG PASS) plus the launch gate's s1 / shuf SMOKE heads, and the chain's exact dump environment -- on CPU (--device cpu --no-lock,
# CUDA_VISIBLE_DEVICES=-1), because the GPU is held by the alternating chains.  One 8-token navtest log (the smallest in job_navtest.json).
# Differences from the chain, all forced by CPU: --device cpu --no-lock; NO --require-bit-identical (CPU arithmetic is not the banked GPU's -- the CTRL-PLAN
# numbers are READ, not gated).  The assemble + verify_nt run on this 1-log dump to exercise those code paths (the real one has 136 logs).
# Writes ONLY under $R.  Usage: bash rehearse_dump.sh
source E:/Projects/TanitAD-artifacts/vdactrk/chain/vdt_env.sh
set -u
R=F:/vdactrk_run/tmp/rehearse_dump
mkdir -p "$R/tmp" "$R/dump"
export TEMP="$R/tmp" TMP="$R/tmp" TMPDIR="$R/tmp" CUDA_VISIBLE_DEVICES=-1
DZ=C:/Users/Admin/dz/DriveZero/DriveRL
export DZ_ROOT=$DZ NUPLAN_DATA_ROOT=E:/Projects/TanitAD/data/nuplan NUPLAN_MAPS_ROOT=E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0 DRIVERL_EVAL_ROOT=$DZ DRIVERL_EVAL_NUPLAN_ROOT=$DZ/nuplan-devkit \
       DRIVERL_EVAL_CONFIG_PATH=$DZ/release/configs/driverl_teacher.yaml DRIVERL_EVAL_CHECKPOINT_PATH=$DZ/release/checkpoints/checkpoint_2400.pt \
       "PYTHONPATH=$DZ/nuplan-devkit;$DZ/src" REFE_SIM_HZ=10 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim TANITAD_REFE_PKG="$PKG"
echo "[$(date -u +%FT%TZ)] start"
# mini job: the smallest log of the chain's own job file, every other field unchanged
$PYD -c "
import json; j=json.load(open('$RUN/plan/job_navtest.json'))
L=sorted(j['logs'], key=lambda r: (len(r['tokens']), r['log']))
j['logs']=[L[0]]; json.dump(j, open('$R/job_1log.json','w'))
print('log', L[0]['log'], 'tokens', len(L[0]['tokens']))
"
S1=$(ls /f/vdactrk_run/gate_s1/work/vdt_*/smoke/aux_drv.pt | head -1)
SH=$(ls /f/vdactrk_run/gate_shuf/work/vdt_*/smoke/aux_drv.pt | head -1)
echo "heads: s0=$RUN/train_s0/aux_drv.pt s1=$S1 shuf=$SH"
$PYD "$PKG/raw/2026-11-28-vdactrk/vdt_dump.py" --job "$R/job_1log.json" --ckpt $C1 --expect-sha256 $C1SHA \
   --head s0=$RUN/train_s0/aux_drv.pt --head s1=$S1 --head shuf=$SH --out-dir "$R/dump" --device cpu --no-lock --jobname vdactrk-rehearse > "$R/dump.log" 2>&1
echo "dump rc $?"
tail -4 "$R/dump.log" | cut -c1-400
for f in "$R"/dump/*.report.json; do echo "report: $(cat "$f" | cut -c1-900)"; done
echo "[$(date -u +%FT%TZ)] verify-dir"
$PYD "$PKG/raw/2026-11-28-vdactrk/vdt_dump.py" --verify-dir "$R/dump" > "$R/verify.log" 2>&1
echo "verify-dir rc $?"; tail -3 "$R/verify.log" | cut -c1-600
echo "[$(date -u +%FT%TZ)] assemble"
$PYD "$PKG/raw/2026-11-28-vdactrk/vdt_dump.py" --assemble "$R/dump" --trk-glob "F:/vdactrk_trk_c1/full/trk_*of2_part*.npz" --assemble-out "$R/nt_1log.npz" > "$R/assemble.log" 2>&1
echo "assemble rc $?"; tail -2 "$R/assemble.log" | cut -c1-600
$PYD $CH/verify_nt.py "$PKG/raw/2026-11-28-vdactrk" "$R/nt_1log.npz" "$R/nt_verify.json" 8 > "$R/verify_nt.log" 2>&1
echo "verify_nt rc $?"; tail -3 "$R/verify_nt.log" | cut -c1-600
echo "[$(date -u +%FT%TZ)] end"
