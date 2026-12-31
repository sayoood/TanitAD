#!/bin/bash
# the whole launch gate on the rehearsal data from the development tree; it must end in FAIL for the suite record and the number of scenes, and for nothing else. trial_run.sh W|C RUNSH = another start script.
. /home/nvidia/hact/env.sh; W2=$H/work2; T=$W2/trial; D=$H/tree_dev; S=$D/stack/scripts; n=${1}a0; export HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$D/stack
WTL=/home/nvidia/tanit-astra-research/models/dinov3_l; mkdir -p $T/gate_$1
[ -s $T/pack.npz ] || $PY $H/mk_trial.py || exit 1
$PY $S/hact2_data.py feats --out $T --basis $W2/p1/basis.npz --weights $WTL --tap 14 | tail -n 1
sed -n '/^argv()/,/^}/p' ${RUNSH:-$H/run_h2.sh} > $T/argv.sh; G=$T/gate_$1; R=$T/runs; CE=$T/cells.npy; CX=x; TAP=14; . $T/argv.sh; argv $n; sed -i "s#$W2/pack2_train.npz#$T/pack.npz#" $G/argv_h2-$n.json
sha=$($PY -c "
import sys; sys.path[:0]=['$S','$D/stack']
import launch_gate as L; print(L.tree_digest(L.tree_manifest('$D')))"); echo '{"commit": "none"}' > $T/suite.json
$PY $S/hact2_gate.py run --profile h2-$n --argv-file $G/argv_h2-$n.json --tree $D --commit 000000000000 --want-tree $sha --suite $T/suite.json --out $G --tap 14 --weights $WTL; echo ZZTRIAL_END $1
