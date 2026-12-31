#!/bin/bash
# r10h_detfit_roll.sh -- MM 4a3d05, 2026-12-21. Lever 1 FIT-set export (PI go "Do 1 and 2 ..."; PREREG_DETFIT.md sha256 55a84590).
# R10-H s0 EMA 21,837 through the hook r10h_hierx2.py (unchanged, md5 ab090ba3) on the 2,089-token navtrain sample, inference seed 0,
# with the navtrain sample read's own bridge argv (sample/r3h_21837/bridge/bridge_wrap_record.json), a NEW --out only. No training.
# GPU protocol of the kit (flock + no GPU app), no python busy, no trainer, md5 of the checkpoint and the hook. Never touches a sealed read's dir.
set -u
export THOR_JOB=r10s3h THOR_TSEED=0 THOR_SUB=nt
. /home/nvidia/r8ns/nt/thor_kit3/thor_env.sh
x2x3_gpu_protocol "$0" "$@"
K=/home/nvidia/r8ns/nt/thor_kit3
DR=/home/nvidia/r8ns/nt/thor_read/r10s3h_s0/detread
HX=/home/nvidia/r8ns/nt/thor_read/r10s3h_s0/detfit; OUT=$HX/bridge_navtrain
NV=/home/nvidia/r8ns/navtrain
CK=/home/nvidia/r8ns/nt/runs/nt-r10s3h-s0/ckpt_ema_21837.pt; MD5=20127f16cb766ab6e79fa2be5ceab728
INP=$NV/inputs/navtrain_sample_inputs.json.gz; BANK=$NV/frame_bank; LOGS=$NV/navsim_logs/trainval; TOKS=$NV/NAVTRAIN_SAMPLE_TOKENS.json
[ "$(md5sum $CK | cut -c1-32)" = "$MD5" ] || { echo ZZDF_REFUSE_md5; exit 10; }
[ "$(md5sum $DR/r10h_hierx2.py | cut -c1-32)" = ab090ba31cd7780631c6c18e1e3de761 ] || { echo ZZDF_REFUSE_hook_md5; exit 10; }
for f in $INP $ROAD $CFG $BANK/index.json $TOKS $DR/r10h_hierx2.py $K/r10_s3_tgpseam.py $T/r8ns_bridge_wrap.py; do
  [ -s "$f" ] || { echo "ZZDF_REFUSE_missing $f"; exit 11; }
done
[ -d $LOGS ] || { echo ZZDF_REFUSE_logs; exit 11; }
[ "$(ps -u nvidia -o comm= | awk '$1 ~ /^python/' | wc -l)" = 0 ] || { echo ZZDF_REFUSE_python_busy; exit 12; }
for p in $THOR_TRAINER_PATTERNS; do pgrep -f "[${p:0:1}]${p:1}" > /dev/null && { echo "ZZDF_REFUSE_trainer $p"; exit 12; }; done
[ ! -e $OUT ] || { echo ZZDF_REFUSE_out_exists; exit 12; }
export R7_GPU_LOCK=$HX/detfit_gpu_token.lock
TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('detfit-r3h',0,log=lambda m:None) or 'NONE')")
[ -n "$TOK" ] && [ "$TOK" != NONE ] || { echo ZZDF_REFUSE_token; exit 14; }
date -u +%FT%TZ > $HX/started.txt
$PY $DR/r10h_hierx2.py $K $T/r8ns_bridge_wrap.py $P/code -- --split navtrain --arms R8_LEGAL --inputs $INP --bank1 $BANK --bank1-kind navtest \
  --logs-root $LOGS --road-plane $ROAD --ckpt $CK --config $CFG --ckpt-md5 $MD5 \
  --label "DIAGNOSTIC (R10-H detector operating-point FIT, navtrain sample 2,089, seed 0, Thor CUDA; never a navtest number)" \
  --device cuda --precision auto --threads 6 --out $OUT --tokens-file $TOKS --gpu-lock-token $TOK --exact-dedup > $HX/bridge.log 2>&1
RC=$?
$PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')"
echo "rc=$RC $(date -u +%FT%TZ)" > $HX/done.txt
if [ $RC = 0 ]; then echo ZZDF_DONE; else echo "ZZDF_FAIL rc=$RC"; fi
