#!/bin/bash
# roll_oracle.sh <TAG> <ARMS comma list> <MODE on|off|shuffle|empty> <TOKENS_FILE|ALL> <GT_NPZ>
#   One navtest roll of A1 EMA-12,478 through agent_oracle.py.  A copy of x2x3_navtest_read.sh (same bridge flags, same K0/KD decision read from the BANKED
#   a1 cuda_controls.json (same ckpt md5, same device), same GPU flock protocol, same post gate) with the bridge called through agent_oracle.py.
#   Output: $E/roll_<TAG>/bridge/{rows_<ARM>.jsonl, seam_<ARM>.npz, oracle_tokens_<MODE>.jsonl}.  Resumable (rows jsonl is appended).
#   Markers: ZZREFUSE_<why> | ZZOROLLED_<TAG>_<ARM>.
set -u
EK=${EK:-/workspace/ep23/code}; E=${E:-/workspace/ep23/out}
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
x2x3_gpu_protocol "$0" "$@"
TAG=${1:?tag}; ARMS=${2:?arms}; MODE=${3:?mode}; TOKF=${4:?tokens|ALL}; GT=${5:?gt npz}
export PATH=/workspace/r8ns/syspy/bin:$PATH
[ ! -e /workspace/locks/PRIORITY_refcv9 ] || { echo "ZZREFUSE_priority_file_present"; exit 18; }
CK=$A1RUN/ckpt_ema_12478.pt; MD5=0dcb5056cde01233cb43185d52cb0118
[ "$(md5sum $CK | cut -c1-32)" = "$MD5" ] || { echo ZZREFUSE_md5; exit 10; }
INP=$NT/inputs/navtest_inputs.json.gz; BANK=$NT/frame_bank; LOGS=$NT/nsdata/openscene/navsim_logs/test; PREP=$X/prep
for f in $INP $SPEED $ROAD $CFG $BANK/index.json $GT $EK/agent_oracle.py; do [ -s "$f" ] || { echo "ZZREFUSE_missing_$(basename $f)"; exit 11; }; done
$PY -c "import json,sys; d=json.load(open('$PREP/G1_CHECK.json')); sys.exit(0 if d['verdict']=='PASS' and d['facts']['n_tokens_inputs']==12146 else 1)" || { echo ZZREFUSE_G1; exit 11; }
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || { echo ZZREFUSE_disk_lt15G; exit 12; }
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] || { echo ZZREFUSE_gpu_busy; exit 14; }
CC=$NTD/x2x3/navtest/a1/cuda_controls.json
[ "$($PY -c "import json;print(json.load(open('$CC')).get('K0_pass'))")" = True ] || { echo ZZREFUSE_K0; exit 13; }
DEDUP=""; [ "$($PY -c "import json;print(json.load(open('$CC')).get('KD_pass'))")" = True ] && DEDUP="--exact-dedup"
D=$E/roll_$TAG; mkdir -p $D/bridge; cd $D; export R7_GPU_LOCK=$D/oracle_gpu_token.lock
if [ "$TOKF" = ALL ]; then TF=""; NEXP=12146; else TF="--tokens-file $TOKF"; NEXP=$($PY -c "import json; print(len(json.load(open('$TOKF'))['tokens']))"); fi
TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('ep23-$TAG',0,log=lambda m:None) or 'NONE')")
[ "$TOK" != NONE ] || { echo "ZZREFUSE_token_$TAG"; exit 14; }
date -Is >> $D/started.txt
$PY $EK/agent_oracle.py $P/code --oracle $MODE --gt-npz $GT -- --split navtest --arms $ARMS --inputs $INP --speed $SPEED --bank1 $BANK --bank1-kind navtest \
   --logs-root $LOGS --road-plane $ROAD --ckpt $CK --config $CFG --ckpt-md5 $MD5 --label "E-P2 oracle-agents $MODE ($TAG), Thor-protocol CUDA on the A5000 pod" \
   --device cuda --precision auto --threads 6 --out $D/bridge $TF --gpu-lock-token $TOK $DEDUP >> $D/bridge.log 2>&1
$PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')"
for A in ${ARMS//,/ }; do
  $PY -c "
import json, os, sys
d, arm, exp = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = json.load(open(os.path.join(d, 'seam_%s.manifest.json' % arm)))
assert m.get('partial') is False and m.get('n_cv_standin_rows', 0) == 0 and m.get('n_missing', 1) == 0 and m.get('n_rows') == exp, m
assert (m.get('KPR') or {}).get('verdict') == 'PASS', m.get('KPR')
" $D/bridge $A $NEXP || { echo "ZZREFUSE_post_gate_${TAG}_$A"; exit 17; }
  touch $D/bridge/READY_$A; echo "ZZOROLLED_${TAG}_$A"
done
