#!/bin/bash
# DERIVED FOR THE THOR SAMPLE READS by code/build_thor_sample_scripts.py from 2026-12-13-scr-reweight/pod/roll_scr.sh (git blob 300efc08d1fda7d3485224447123a0eab3f4f629; named, counted edits; see EDITS there). Do not hand-edit.
# The pod text below is kept as it was except those edits; remaining mentions of the pod / B_POD in comments are history, not behaviour.
# DERIVED FOR SCR-REWEIGHT by code/build_scr_scripts.py from fanhead/pod/roll_fan.sh (named edits only; see EDITS there). Do not hand-edit.
# roll_fan.sh <TAG> <CKPT> <ARMS comma list> <DUMP on|off> [TOKENS_FILE]
#   A copy of x2x3_roll_sample.sh (same K0 cuda controls -> --exact-dedup decision, GPU flock protocol, GPU lock token, flags, config, post-gate)
#   with ONE change: the bridge is called through fan_dump.py (``--fan-dump on|off``) instead of r8ns_bridge_wrap.py.  TOKENS_FILE defaults to the
#   registered sample ($SAMPLE, 2,089 tokens).  Output: $FHD/roll_<TAG>/bridge/{seam_<ARM>.npz, rows_<ARM>.jsonl, fan_<ARM>.npz (dump on), fan_dump_record.json}.
#   Markers: ZZSROLLED_<TAG>_<ARM> | ZZREFUSE_<why>.
#   nohup setsid bash roll_fan.sh fh12478 $A1RUN/ckpt_ema_12478.pt R8_LEGAL,R8_LEGAL_s1 on > roll_fh12478.out 2>&1 < /dev/null &
set -u
FHK=${FHK:-${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit2}/scrrw}                          # where fan_dump_scr.py / fan_headroom.py live on Thor
export THOR_JOB=scrrw; . "${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit2}/thor_env.sh"   # THOR: the attribution env (arm tree + patched scorer, arm config, battery, rank=blended), thor_env.sh
SCRD=$THOR_X; X23=$SCRD; mkdir -p $SCRD
x2x3_gpu_protocol "$0" "$@"
[ "${TANITAD_R10_EVAL_RANK:-}" = blended ] || { echo ZZREFUSE_eval_rank_not_blended; exit 9; }
TAG=${1:?tag}; CK=${2:?ckpt}; ARMS=${3:?arms}; DUMP=${4:?dump on|off}; TOKF=${5:-$SAMPLE}
case "$DUMP" in on|off) ;; *) echo "ZZREFUSE_dump_flag '$DUMP'"; exit 9;; esac
[ -s "$CK" ] || { echo ZZREFUSE_no_ckpt; exit 13; }
[ -s "$FHK/fan_dump_scr.py" ] && [ -s "$FHK/scr_core.py" ] || { echo ZZREFUSE_no_fan_dump_scr_py; exit 13; }
FHD=$X23/dump; D=$FHD/roll_$TAG; mkdir -p $D/bridge $FHD; cd $D
export R7_GPU_LOCK=$D/fanhead_gpu_token.lock
MD5=$(md5sum $CK | cut -c1-32)
EXP=$($PY -c "import json,sys; print(len(json.load(open('$TOKF'))['tokens']))")
# K0 cuda controls: one per checkpoint, reused across the smoke and full rolls (it only decides --exact-dedup)
CC=$FHD/cuda_controls_$MD5.json
if [ ! -s $CC ]; then
  R8_TEST_CKPT=$CK R8_TEST_CONFIG=$CFG R8_TEST_DEVICE=cuda $PY $T/r8ns_cuda_controls.py $P $CC > $D/cuda_controls.log 2>&1
fi
[ "$($PY -c "import json;print(json.load(open('$CC')).get('K0_pass'))")" = True ] || { echo "ZZREFUSE_K0_$TAG"; exit 13; }
DEDUP=""; [ "$($PY -c "import json;print(json.load(open('$CC')).get('KD_pass'))")" = True ] && DEDUP="--exact-dedup"
TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('scrrw-$TAG',0,log=lambda m:None) or 'NONE')")
[ "$TOK" != NONE ] || { echo "ZZREFUSE_token_$TAG"; exit 14; }
$PY $FHK/fan_dump_scr.py $P/code --fan-dump $DUMP --expect-n 149 -- --split navtrain --arms $ARMS --inputs $SAMPLE_INP --bank1 $SAMPLE_BANK \
    --bank1-kind navtest --logs-root $SAMPLE_LOGS --road-plane $ROAD --ckpt $CK --config $CFG --ckpt-md5 $MD5 \
    --label "SCR-REWEIGHT fan roll, $TAG, dump $DUMP (navtrain sample; never a navtest number)" --device cuda \
    --precision auto --threads 6 --out $D/bridge --tokens-file $TOKF --gpu-lock-token $TOK $DEDUP > $D/bridge.log 2>&1
$PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')"
for A in ${ARMS//,/ }; do
  $PY -c "
import json, os, sys
d, arm, exp, dump = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
m = json.load(open(os.path.join(d, 'seam_%s.manifest.json' % arm)))
assert m.get('partial') is False and m.get('n_cv_standin_rows', 0) == 0 and m.get('n_missing', 1) == 0 and m.get('n_rows') == exp, m
if dump == 'on':
    r = json.load(open(os.path.join(d, 'fan_dump_record.json')))
    a = r['arms'][arm]
    assert r['verdict'] == 'OK' and a['n_tokens'] == exp and a['rows_crosscheck']['status'] == 'PASS' and a['rows_crosscheck']['n_model_rows_without_fan'] == 0, a
" $D/bridge $A $EXP $DUMP || { echo "ZZREFUSE_post_gate_${TAG}_$A"; exit 17; }
  touch $D/bridge/READY_$A; echo "ZZSROLLED_${TAG}_$A"
done
