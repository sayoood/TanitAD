#!/bin/bash
# H-HACT2-14 (PREREG_HACT2N.md), detached: after the long run Zf0 and everything its chain reads, before the rest of the second seed Tf1: arm Sa0 = the recipe of Ma0 on as many scenes spread over all recordings. Then Tf1 goes on. DRY=1 says what it would do.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; C=$(cat $H/COMMIT.teach); C12=${C:0:12}; T=$H/tree_$C12; S=$T/stack/scripts; Q=$H/sim/thin_gate; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; mkdir -p $Q
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZTHIN_FAIL $*"; rm -f $YF; exit 1; }
lock() { exec 9>"$LOCKF"; flock -w 14400 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
argv() { $PY - "$Q/argv.json" <<PY
import json, sys
v = json.load(open("$H/runs2/Ma0/config.json"))["argv"]; g = lambda k: v.index(k) + 1
v[g("--packs")] = "$W2/pack2_thin_train.npz,$W2/pack2_thin_x.npz"; v[g("--cells")] = "$W2/p1/cells.npy,$W2/px/cells.npy"; v[g("--out")] = "$H/runs2/Sa0"
# Ma0 trained before these options were there; the launch check wants every one named: the values are those its own profile declares
sys.path[:0] = ["$S", "$T/stack"]; import hact2_gate as G
for k, x in {**G.PROFILES["h2-Ma0"]["expect"], "start-file": "none", "weights": "none", "soft-file": "none"}.items():
    if "--" + k not in v: v += ["--" + k, str(x)]
json.dump(v, open(sys.argv[1], "w"))
PY
}
[ -s $W2/pack2_thin_x.npz ] && [ -s $W2/pack2_thin_train.npz ] && [ -d $S ] && grep -q '"status": "PASS"' $H/gate/G-SUITE_$C12.json && [ -s $I/y3_d.npz ] && [ -s $I/Ma0_d.npz ] || die "something is not there"; argv
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
[ "${DRY:-0}" = 1 ] && { say "DRY commit $C12, argv $(cat $Q/argv.json)"; $PY -c "import sys; sys.path[:0]=['$S','$T/stack']; import json, hact2_gate as G; print('refusals', G.argv_refusals(G.PROFILES['h2-Ma0'], json.load(open('$Q/argv.json')), open('$H/TAP_H2').read().strip()))"; exit 0; }
say "ZZTHIN_START commit $C12, second start: the long run and its reads are over"; lock
if [ ! -e $H/runs2/Sa0/final.pt ]; then f=$Q/PASS_${C12}_h2-Ma0.json
  [ -s $f ] || { $PY $S/hact2_gate.py run --profile h2-Ma0 --argv-file $Q/argv.json --tree $T --commit $C --want-tree $(cat $H/WANT_$C12) --suite $H/gate/G-SUITE_$C12.json --out $Q --tap $(cat $H/TAP_H2) --weights $ENC > $Q/gate.log 2>&1 9>&-; say "$(grep ZZHACTGATE $Q/gate.log | tail -n 1 | cut -c1-600)"; }
  [ -s $f ] || die "gate refused"; mkdir -p $H/runs2/Sa0; $PY $S/hact2_gate.py exec --pass-file $f --argv-file $Q/argv.json >> $H/runs2/Sa0/train.log 2>&1 9>&-; [ -e $H/runs2/Sa0/final.pt ] || die "training: $(tail -n 1 $H/runs2/Sa0/train.log | cut -c1-300)"; fi
say "ZZTHIN_TRAINED $(tail -n 1 $H/runs2/Sa0/train.log | cut -c1-200)"
for s in d r1s0; do c=$W2/p1; [ $s = r1s0 ] && c=$W2/p_r1; [ -s $I/Sa0_$s.npz ] || $PY $S/hact2_read.py infer --run $H/runs2/Sa0 --pack $W2/pack2_$s.npz --cells $c/cells.npy --out $I/Sa0_$s.npz >> $W2/log/infer_h2.log 2>&1 9>&- || die "picks $s"; done; rel; trap - EXIT; exec 9>&-
$PY $H/thin_read.py > $W2/READ_THIN.txt 2>&1 || die "read: $(tail -n 1 $W2/READ_THIN.txt | cut -c1-300)"; say "$(tail -n 1 $W2/READ_THIN.txt)"
if [ -s $H/runs2/Tf1/ckpt.pt ] && [ ! -e $H/runs2/Tf1/final.pt ]; then cp $H/COMMIT.enc $H/COMMIT.tmp && mv $H/COMMIT.tmp $H/COMMIT; unset PYTHONPATH; lock; bash $H/run_h2.sh Tf1 9>&- && say "ZZTHIN_TF1 done" || say "ZZTHIN_TF1 stopped"; rel; trap - EXIT; fi; say ZZTHIN_DONE
