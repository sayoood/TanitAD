#!/bin/bash
# roll_q.sh <TAG> <CKPT> <ARMS comma list> [TOKENS_FILE]
#   roll_fan.sh (E-NS-HEAD) with ONE change: the bridge is called through fan_dump_q.py (fan dump ON, plus the read-only q tap on the LAST cascade confidence head),
#   so the fan npz is written by the unchanged fan_dump.py code and q_<ARM>.npz sits beside it.  Same K0 cuda controls, GPU flock protocol, flags, config and post-gate as roll_fan.sh.
#   Output: $L7D/roll_<TAG>/bridge/{seam_<ARM>.npz, rows_<ARM>.jsonl, fan_<ARM>.npz, q_<ARM>.npz, fan_dump_record.json, fan_dump_q_record.json}.
#   Markers: ZZQROLLED_<TAG>_<ARM> | ZZREFUSE_<why>.
#   nohup setsid bash roll_q.sh l7q12478 $A1RUN/ckpt_ema_12478.pt R8_LEGAL,R8_LEGAL_s1 > roll_l7q12478.out 2>&1 < /dev/null &
set -u
L7K=${L7K:-/workspace/r8ns/x2x3kit/l7ns1}                            # this kit (flat)
FHK=${FHK:-/workspace/r8ns/x2x3kit/fanhead}                          # where the UNCHANGED fan_dump.py lives (E-NS-HEAD kit)
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
x2x3_gpu_protocol "$0" "$@"
TAG=${1:?tag}; CK=${2:?ckpt}; ARMS=${3:?arms}; TOKF=${4:-$SAMPLE}
QPASSES=${QPASSES:-2}; QPARTS=${QPARTS:-117,32}                      # DDIM ladder passes; the 117 base + 32 extra candidates decoded in two calls (see BUILD_NOTES)
[ -s "$CK" ] || { echo ZZREFUSE_no_ckpt; exit 13; }
[ -s "$L7K/fan_dump_q.py" ] || { echo ZZREFUSE_no_fan_dump_q_py; exit 13; }
[ -s "$FHK/fan_dump.py" ] || { echo ZZREFUSE_no_fan_dump_py; exit 13; }
L7D=$X23/l7ns1; D=$L7D/roll_$TAG; mkdir -p $D/bridge $L7D; cd $D
export FANHEAD_CODE=$FHK
export R7_GPU_LOCK=$D/l7ns1_gpu_token.lock
MD5=$(md5sum $CK | cut -c1-32)
EXP=$($PY -c "import json,sys; print(len(json.load(open('$TOKF'))['tokens']))")
# K0 cuda controls: the E-NS-HEAD roll's file for this checkpoint is reused (it only decides --exact-dedup); computed here only if absent
CC=$X23/fanhead/cuda_controls_$MD5.json
[ -s $CC ] || CC=$L7D/cuda_controls_$MD5.json
if [ ! -s $CC ]; then
  R8_TEST_CKPT=$CK R8_TEST_CONFIG=$CFG R8_TEST_DEVICE=cuda $PY $T/r8ns_cuda_controls.py $P $CC > $D/cuda_controls.log 2>&1
fi
[ "$($PY -c "import json;print(json.load(open('$CC')).get('K0_pass'))")" = True ] || { echo "ZZREFUSE_K0_$TAG"; exit 13; }
DEDUP=""; [ "$($PY -c "import json;print(json.load(open('$CC')).get('KD_pass'))")" = True ] && DEDUP="--exact-dedup"
# the banked E-NS-HEAD roll's bridge argv carries NO --exact-dedup; Q2 compares against that roll, so a different decision is refused here, not discovered in Q2
[ -z "$DEDUP" ] || { echo "ZZREFUSE_dedup_differs_from_banked_roll (banked bridge_argv has no --exact-dedup)"; exit 13; }
TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('l7ns1-$TAG',0,log=lambda m:None) or 'NONE')")
[ "$TOK" != NONE ] || { echo "ZZREFUSE_token_$TAG"; exit 14; }
$PY $L7K/fan_dump_q.py $P/code --fan-dump on --expect-n 149 --q-expect-passes $QPASSES --q-expect-parts $QPARTS -- --split navtrain --arms $ARMS --inputs $SAMPLE_INP --bank1 $SAMPLE_BANK \
    --bank1-kind navtest --logs-root $SAMPLE_LOGS --road-plane $ROAD --ckpt $CK --config $CFG --ckpt-md5 $MD5 \
    --label "L7-NS-1 q-tap fan roll, $TAG (navtrain sample; never a navtest number)" --device cuda \
    --precision auto --threads 6 --out $D/bridge --tokens-file $TOKF --gpu-lock-token $TOK $DEDUP > $D/bridge.log 2>&1
$PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')"
for A in ${ARMS//,/ }; do
  $PY -c "
import json, os, sys
d, arm, exp = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = json.load(open(os.path.join(d, 'seam_%s.manifest.json' % arm)))
assert m.get('partial') is False and m.get('n_cv_standin_rows', 0) == 0 and m.get('n_missing', 1) == 0 and m.get('n_rows') == exp, m
r = json.load(open(os.path.join(d, 'fan_dump_record.json')))
a = r['arms'][arm]
assert r['verdict'] == 'OK' and a['n_tokens'] == exp and a['rows_crosscheck']['status'] == 'PASS' and a['rows_crosscheck']['n_model_rows_without_fan'] == 0, a
assert a['q']['status'] == 'PASS' and a['q']['n_tokens'] == exp, a.get('q')
qr = json.load(open(os.path.join(d, 'fan_dump_q_record.json')))
assert qr['verdict'] == 'OK', qr
" $D/bridge $A $EXP || { echo "ZZREFUSE_post_gate_${TAG}_$A"; exit 17; }
  touch $D/bridge/READY_$A; echo "ZZQROLLED_${TAG}_$A"
done
