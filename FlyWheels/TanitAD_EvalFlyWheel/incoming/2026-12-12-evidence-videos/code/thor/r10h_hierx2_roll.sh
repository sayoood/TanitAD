#!/bin/bash
# r10h_hierx2_roll.sh -- MM 4a3d05, 2026-12-21. The second diagnostic pass (r10h_hierx2.py: fan, objects, BEV map, goal tokens, behaviours), seed 0 only; same protocol as r10h_hierx_roll.sh. PI: "I dont see the trajectory fan ... the detected objects and the generated bev map ...".
# DIAGNOSTIC, not a sealed read: R10-H s0 EMA 21,837, the sealed navtest roll's exact bridge argv, restricted to the 276 clip scenes (--tokens-file), through r10h_hierx.py.
# GPU protocol of the kit (flock + no GPU app), no python busy, no trainer, md5 of the checkpoint, NEW output dir only. Never touches the sealed read's dirs.
set -u
export THOR_JOB=r10s3h THOR_TSEED=0 THOR_SUB=nt
. /home/nvidia/r8ns/nt/thor_kit3/thor_env.sh
x2x3_gpu_protocol "$0" "$@"
K=/home/nvidia/r8ns/nt/thor_kit3
HX=/home/nvidia/r8ns/nt/thor_read/r10s3h_s0/hierx2; OUT=$HX/bridge_navtest
CK=/home/nvidia/r8ns/nt/runs/nt-r10s3h-s0/ckpt_ema_21837.pt; MD5=20127f16cb766ab6e79fa2be5ceab728
INP=$NT/inputs/navtest_inputs.json.gz; BANK=$NT/frame_bank; LOGS=$NT/nsdata/openscene/navsim_logs/test
[ "$(md5sum $CK | cut -c1-32)" = "$MD5" ] || { echo ZZHX_REFUSE_md5; exit 10; }
for f in $INP $SPEED $ROAD $CFG $BANK/index.json $HX/clip_tokens.json $HX/r10h_hierx2.py $K/r10_s3_tgpseam.py $T/r8ns_bridge_wrap.py; do
  [ -s "$f" ] || { echo "ZZHX_REFUSE_missing $f"; exit 11; }
done
[ "$(ps -u nvidia -o comm= | awk '$1 ~ /^python/' | wc -l)" = 0 ] || { echo ZZHX_REFUSE_python_busy; exit 12; }
for p in $THOR_TRAINER_PATTERNS; do pgrep -f "[${p:0:1}]${p:1}" > /dev/null && { echo "ZZHX_REFUSE_trainer $p"; exit 12; }; done
[ ! -e $OUT ] || { echo ZZHX_REFUSE_out_exists; exit 12; }
export R7_GPU_LOCK=$HX/hierx2_gpu_token.lock   # gpu_lock.py reads its lock path from here (thor_s3_navtest_read.sh sets it the same way)
TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hierx2-r3h',0,log=lambda m:None) or 'NONE')")
[ -n "$TOK" ] && [ "$TOK" != NONE ] || { echo ZZHX_REFUSE_token; exit 14; }
date -u +%FT%TZ > $HX/started.txt
$PY $HX/r10h_hierx2.py $K $T/r8ns_bridge_wrap.py $P/code -- --split navtest --arms R8_LEGAL --inputs $INP --speed $SPEED --bank1 $BANK --bank1-kind navtest \
  --logs-root $LOGS --road-plane $ROAD --ckpt $CK --config $CFG --ckpt-md5 $MD5 \
  --label "DIAGNOSTIC (R10-H full output export for the evidence reel, 276 clip scenes, seed 0, Thor CUDA)" --device cuda --precision auto --threads 6 \
  --out $OUT --tokens-file $HX/clip_tokens.json --gpu-lock-token $TOK --exact-dedup > $HX/bridge.log 2>&1
RC=$?
$PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')"
echo "rc=$RC $(date -u +%FT%TZ)" > $HX/done.txt
if [ $RC = 0 ]; then echo ZZHX_DONE; else echo "ZZHX_FAIL rc=$RC"; fi
