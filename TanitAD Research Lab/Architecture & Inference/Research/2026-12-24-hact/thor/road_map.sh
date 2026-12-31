#!/bin/bash
cd /home/nvidia/hact; . ./env.sh > /dev/null 2>&1; export MC CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1; D=sim/phys; NP="$R10RL_IN_PDM_CODE_DIR:$PYTHONPATH"
for i in 0 1 2 3 4 5 6 7; do (OMP_NUM_THREADS=1 PYTHONPATH=$NP nice -n 15 $LPY $D/rmap_lab.py train ${1:-9000} $i 8; OMP_NUM_THREADS=1 PYTHONPATH=$NP nice -n 15 $LPY $D/rmap_lab.py d ${2:-0} $i 8) > $D/rl$i.log 2>&1 & done; wait; tail -qn 2 $D/rl?.log
nice -n 15 $PY $D/rmap_fit.py ${3:-4} 8 2>&1 | tee $D/rmap_fit.log; nice -n 15 $PY $D/rmap_read.py Bf0 Tf0 2>&1 | tee $D/rmap_read.txt; echo RMAP_END
