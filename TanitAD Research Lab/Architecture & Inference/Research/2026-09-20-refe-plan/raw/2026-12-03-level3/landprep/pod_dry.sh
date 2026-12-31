#!/bin/bash
# POD DRY RUN (no real mint).  Scratch key under gateprep (NOT ~/.config), scratch --out, never writes LAUNCH_TOKEN.json.
# usage: pod_dry.sh <phase>   phase = refusals | checks (G-HYG,G-DVB,G-LIVE,G-EVAL, CPU smoke) | suite (suite-prerun) | all-ckpt (G-CKPT)
G=/workspace/refe/gateprep; PKG=${PKG:-$G/pkg_dry}; PY=/workspace/refe/venv/bin/python
COMMIT=${COMMIT:-b871e5e62906afc6603e63908b43f921b3ddbef7}      # TIP the dry pkg was cut from (+ the staged overlay: NOT a landed commit)
export TANITAD_GATE_KEY_FILE=$G/dry.key CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$G/pyt PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} MKL_NUM_THREADS=${OMP_NUM_THREADS:-16} CUBLAS_WORKSPACE_CONFIG=:4096:8
export REFE_BACKBONE_ROOT=/workspace/refe/smoke/empty_bb TMPDIR=$G/tmp; mkdir -p $TMPDIR $G/logs
# the argv: the chain's own TRAIN argv for seed 0 (profile refe_level3_s0red), with a scratch --out
ARGS=$(cd /workspace/refe/run && DRY=1 STAGES=TRAIN ./l3_chain.sh 2>&1 | grep -a 'l3_train.py' | head -n 1 | sed -E 's/.*l3_train\.py //; s#--out [^ ]+#--out '$G'/dry_out/l3_seed0#')
echo "$ARGS" > $G/dry_args.txt
cd $PKG/refe
case $1 in
 refusals) $PY launch_gate.py refusals --profile refe_level3_s0red --pkg $PKG --args "$ARGS" ;;
 checks)   $PY launch_gate.py run --profile refe_level3_s0red --pkg $PKG --args "$ARGS" --out-dir $G/dry_gate_checks --commit $COMMIT --only G-HYG,G-DVB,G-LIVE,G-EVAL ;;
 ckpt)     $PY launch_gate.py run --profile refe_level3_s0red --pkg $PKG --args "$ARGS" --out-dir $G/dry_gate_ckpt --commit $COMMIT --only G-CKPT ;;
 suite)    $PY launch_gate.py suite-prerun --profile refe_level3_s0red --pkg $PKG --commit $COMMIT --out $G/dry_suite_evidence.json ;;
 *) echo "phase?"; exit 2;;
esac
