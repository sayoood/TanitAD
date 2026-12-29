#!/bin/bash
# card H-HACT2-26, processor only, niced: prep R1 -> official scorer -> price -> prep D -> official scorer -> read. log: free/together.out; ends ZZTOGETHER_DONE or ZZTOGETHER_FAIL
. /home/nvidia/hact/env.sh; T=$H/tree_8f1e751356fe; S=$T/stack/scripts; export FREE_OUT=$H/work2/free/together FREE_LOOK=$H/work2/free/look RUNS=Tp0,Tf0,Tf1 CODE=$T SC TREE_LAUNCH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T/stack:$S:$PYTHONPATH; mkdir -p $FREE_OUT
J="nice -n 9 $PY $H/free/together.py"
sc() { nice -n 9 $LPY $S/hact2_free.py score --plans $FREE_OUT/plans_$1.npz --pack $H/work2/pack2_$1.npz --metric-cache $2 --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $FREE_OUT/s_$1 --workers 8 | tail -n 1; }
{ $J prep r1s0 && sc r1s0 $MCS && $J choose && $J prep d && sc d $MC && $J read; } && echo "$(date -u +%FT%TZ) ZZTOGETHER_DONE" || { echo "$(date -u +%FT%TZ) ZZTOGETHER_FAIL"; exit 1; }
