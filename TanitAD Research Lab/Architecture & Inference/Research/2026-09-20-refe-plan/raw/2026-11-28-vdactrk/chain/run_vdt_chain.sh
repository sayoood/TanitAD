#!/bin/bash
# VDAC-TRK GPU chain (MM build agent 2026-11-29). Resumable by markers in F:/vdactrk_run/markers. Log: F:/vdactrk_run/CHAIN.log (UTC).
# Order: tokens (MINT.DONE) -> frames chain.DONE -> vdf_verify (POOL50 0 missing) -> per arm s0, shuf, s1: GPU lock + memgate + train (own PASS token) + zero-grad gate
#        -> navtest dump of the three heads (per-log lock inside vdt_dump) -> assemble F:/vdactrk_run/nt.npz -> verify with vdt_read.load_dump -> hook for HC40 (B6).
# Markers: FRAMES_VERIFY.DONE | TRAIN_<arm>.DONE/.FAILED | ZG_<arm>.DONE/.FAILED | DUMP.DONE/.FAILED | ASSEMBLE.DONE | CHAIN.DONE | CHAIN.FAILED
source E:/Projects/TanitAD-artifacts/vdactrk/chain/vdt_env.sh
set -u
M=$RUN/markers
FR=F:/vdactrk_frames/_fetch
die() { echo "$1 $(date -u +%FT%TZ)" > $M/CHAIN.FAILED; say "CHAIN FAILED: $1"; exit 1; }
say "CHAIN start pid $$"
# ---- 0. tokens
until [ -f $M/MINT.DONE ]; do
  ls $M/MINT_*.FAILED > /dev/null 2>&1 && die "a launch gate is not PASS: $(ls $M/MINT_*.FAILED | tr '\n' ' ')"
  [ -f $M/MINT.FAILED ] && die "mint failed before the gates ran"
  sleep 120
done
say "tokens present: $(ls $RUN/gate_*/PASS_*.json | tr '\n' ' ')"
# ---- 1. frames
say "waiting for $FR/chain.DONE"
until [ -f $FR/chain.DONE ]; do
  [ -f $FR/chain.STOPPED ] && die "frames chain STOPPED (not DONE)"
  sleep 300
done
say "frames chain.DONE seen"
if [ ! -f $M/FRAMES_VERIFY.DONE ]; then
  memgate verify
  (cd E:/Projects/TanitAD-artifacts/vdactrk/fetch && C:/Users/Admin/venvs/tanitad/Scripts/python.exe vdf_verify.py --root F:/vdactrk_frames > $RUN/logs/vdf_verify.log 2>&1)
  rc=$?
  C:/Users/Admin/venvs/tanitad/Scripts/python.exe -c "
import json,sys
d=json.load(open('F:/vdactrk_frames/FRAMES_VERIFY.json'))
p=d['sets']['POOL50']
print('POOL50 missing',p['n_missing_keys'],'keys',p['keys'],'verifier_ok',d.get('verifier_ok'))
sys.exit(0 if p['n_missing_keys']==0 and d.get('verifier_ok') else 1)" >> $RUN/logs/vdf_verify.log 2>&1 \
    || die "POOL50 not complete or verifier not ok (vdf_verify rc $rc): $(tail -1 $RUN/logs/vdf_verify.log)"
  date -u +%FT%TZ > $M/FRAMES_VERIFY.DONE; say "vdf_verify: $(tail -1 $RUN/logs/vdf_verify.log)"
fi
# ---- GPU lock (stage2_sft.take_lock protocol: O_EXCL create unless the chain_active mark exists; release only if the content is ours)
ME="{\"job\": \"vdactrk-train\", \"pid\": $$, \"host\": \"$(hostname)\"}"
take_lock() { until [ ! -e "$MARK" ] && ( set -o noclobber; printf '%s' "$ME" > "$LOCK" ) 2> /dev/null; do say "waiting for the GPU lock ($(cat "$LOCK" 2>/dev/null | cut -c1-80))"; sleep 60; done; say "GPU lock taken"; }
release_lock() { [ "$(cat "$LOCK" 2>/dev/null)" = "$ME" ] && rm -f "$LOCK" && say "GPU lock released"; }
trap release_lock EXIT
# ---- 2. train + zero-grad gate per arm
cd "$PKG/refe" || die "no shipped tree $PKG"
for arm in s0 shuf s1; do
  if [ ! -f $M/TRAIN_$arm.DONE ]; then
    [ -f $M/TRAIN_$arm.FAILED ] && die "TRAIN_$arm.FAILED present from an earlier run"
    [ -e $RUN/train_$arm ] && [ -n "$(ls -A $RUN/train_$arm 2>/dev/null)" ] && die "$RUN/train_$arm is not empty and has no DONE marker (a run never writes over another): inspect it"
    TOK=$(ls $RUN/gate_$arm/PASS_*.json | head -1); [ -n "$TOK" ] || die "no PASS token for $arm"
    ARGS=$(args_for $arm)
    memgate train_$arm
    take_lock
    memgate train_$arm
    say "TRAIN $arm start (token $TOK)"
    TANITAD_VDT_GATE_TOKEN="$TOK" $PYD vdt_train.py $ARGS > $RUN/logs/train_$arm.log 2>&1
    rc=$?
    release_lock
    if [ $rc -ne 0 ] || [ ! -f $RUN/train_$arm/done.json ]; then echo "rc $rc" > $M/TRAIN_$arm.FAILED; die "TRAIN $arm rc $rc: $(tail -2 $RUN/logs/train_$arm.log | tr '\n' ' ' | cut -c1-300)"; fi
    date -u +%FT%TZ > $M/TRAIN_$arm.DONE; say "TRAIN $arm DONE: $(grep -a ZZVDT_TRAIN_DONE $RUN/logs/train_$arm.log | tail -1)"
  fi
  if [ ! -f $M/ZG_$arm.DONE ]; then
    CUDA_VISIBLE_DEVICES=-1 $PYD $CH/vdt_zerograd.py --train-dir $RUN/train_$arm --out $RUN/train_$arm/zerograd.json > $RUN/logs/zg_$arm.log 2>&1
    if [ $? -ne 0 ]; then echo "see zg_$arm.log" > $M/ZG_$arm.FAILED; die "ZEROGRAD gate FAILED for $arm: $(grep -a ZZVDTZG $RUN/logs/zg_$arm.log | cut -c1-300)"; fi
    date -u +%FT%TZ > $M/ZG_$arm.DONE; say "ZEROGRAD $arm: $(grep -a ZZVDTZG $RUN/logs/zg_$arm.log | cut -c1-200)"
  fi
done
# ---- 3. navtest dump of the three heads (vdt_dump takes the GPU lock per log and has its own memgate; resumable: it skips finished logs)
if [ ! -f $M/DUMP.DONE ]; then
  [ -f $RUN/plan/job_navtest.json ] || $PYD $CH/nt_job.py > $RUN/logs/nt_job.log 2>&1 || die "nt_job failed: $(tail -1 $RUN/logs/nt_job.log)"
  DZ=C:/Users/Admin/dz/DriveZero/DriveRL
  export DZ_ROOT=$DZ NUPLAN_DATA_ROOT=E:/Projects/TanitAD/data/nuplan NUPLAN_MAPS_ROOT=E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0 DRIVERL_EVAL_ROOT=$DZ DRIVERL_EVAL_NUPLAN_ROOT=$DZ/nuplan-devkit \
         DRIVERL_EVAL_CONFIG_PATH=$DZ/release/configs/driverl_teacher.yaml DRIVERL_EVAL_CHECKPOINT_PATH=$DZ/release/checkpoints/checkpoint_2400.pt \
         "PYTHONPATH=$DZ/nuplan-devkit;$DZ/src" REFE_SIM_HZ=10 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim TANITAD_REFE_PKG="$PKG"
  unset CUDA_VISIBLE_DEVICES
  say "DUMP start"
  $PYD "$PKG/raw/2026-11-28-vdactrk/vdt_dump.py" --job $RUN/plan/job_navtest.json --ckpt $C1 --expect-sha256 $C1SHA \
     --head s0=$RUN/train_s0/aux_drv.pt --head s1=$RUN/train_s1/aux_drv.pt --head shuf=$RUN/train_shuf/aux_drv.pt --out-dir $RUN/dump_nt --require-bit-identical --jobname vdactrk-dump >> $RUN/logs/dump_nt.log 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "rc $rc" > $M/DUMP.FAILED; die "DUMP rc $rc (4 = CTRL-PLAN not bit-identical): $(tail -2 $RUN/logs/dump_nt.log | tr '\n' ' ' | cut -c1-300)"; fi
  date -u +%FT%TZ > $M/DUMP.DONE; say "DUMP DONE"
fi
if [ ! -f $M/ASSEMBLE.DONE ]; then
  $PYD "$PKG/raw/2026-11-28-vdactrk/vdt_dump.py" --assemble $RUN/dump_nt --trk-glob "F:/vdactrk_trk_c1/full/trk_*of2_part*.npz" --assemble-out $RUN/nt.npz > $RUN/logs/assemble.log 2>&1 || die "assemble failed: $(tail -1 $RUN/logs/assemble.log | cut -c1-300)"
  $PYD $CH/verify_nt.py "$PKG/raw/2026-11-28-vdactrk" $RUN/nt.npz $RUN/nt_verify.json >> $RUN/logs/assemble.log 2>&1 || die "nt.npz FAILED the vdt_read loader check: $(tail -1 $RUN/logs/assemble.log | cut -c1-300)"
  date -u +%FT%TZ > $M/ASSEMBLE.DONE; say "ASSEMBLE DONE: $(tail -1 $RUN/logs/assemble.log | cut -c1-200)"
fi
# ---- 4. HOOK: HC40 dump (build item B6, another agent; it writes F:/vdactrk_hc40_c1/hc40_dump.npz). NOT RUN HERE.
#   Needs: tracked states for C1's proposals on the 40 HC40 logs, then vdt_dump.py --job <hc40 job> --head s0=... --head s1=... --head shuf=... --out-dir F:/vdactrk_run/dump_hc40
#          and vdt_dump.py --assemble F:/vdactrk_run/dump_hc40 --trk-glob <B6 tracker parts> --assemble-out F:/vdactrk_run/hc40.npz --hc40
#   Add the commands here once B6 lands (then the heads are read from $RUN/train_*/aux_drv.pt exactly as above).
date -u +%FT%TZ > $M/CHAIN.DONE; say "CHAIN DONE (navtest dump assembled: $RUN/nt.npz; HC40 hook not run)"
