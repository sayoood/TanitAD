#!/bin/bash
# waits for my reads on the processor, then the road check in eight parts and its read
cd /home/nvidia/hact; . ./env.sh > /dev/null 2>&1; export MC CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; D=sim/phys
until [ $(grep -l "DONE\|Error" $D/tr_O*.out | wc -l) = 4 ]; do sleep 2; done
$PY $D/poses.py || { echo EDGE_FAIL poses; exit 1; }
for i in 0 1 2 3 4 5 6 7; do PYTHONPATH=$R10RL_IN_PDM_CODE_DIR:$PYTHONPATH nice -n 15 $LPY $D/edge.py $i 8 > $D/e$i.log 2>&1 & done; wait; tail -qn 1 $D/e?.log
nice -n 12 $PY $D/edge_read.py > $D/edge.txt 2>&1; cat $D/edge.txt; echo EDGE_END
