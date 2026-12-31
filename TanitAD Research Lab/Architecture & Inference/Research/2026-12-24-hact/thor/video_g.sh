#!/bin/bash
# goals and goal swap on two scenes of every test recording; starts when the film's parts are done; processor only
cd /home/nvidia/hact/video; export VID=/home/nvidia/hact/video/g/ STEP=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TH=3 OMP_NUM_THREADS=3; PY=/home/nvidia/venvs/tanitad-train/bin/python
$PY g_pick.py || exit 1
for k in $(seq 1 400); do pgrep -f "[v]id.py part" > /dev/null || break; sleep 3; done
for i in 0 1 2; do nice -n 12 $PY extract2.py feats $i 3 > g/feat$i.out 2>&1 & done; wait; nice -n 12 $PY extract2.py join 3 || { echo ZZGOALS_FAIL; exit 1; }
for w in none S T O; do nice -n 12 $PY swap2.py $w & done; wait; $PY g_read.py && echo ZZGOALS_END || echo ZZGOALS_FAIL
