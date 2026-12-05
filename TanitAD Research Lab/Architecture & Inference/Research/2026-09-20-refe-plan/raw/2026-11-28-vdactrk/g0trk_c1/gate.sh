#!/bin/bash
# waits for both shards, then the DET re-dump (first 100 sorted tokens) and the G0-TRK-C1 verify
export PYTHONPATH="F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896" OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 PYTHONUNBUFFERED=1
PY=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe
R=F:/vdactrk_trk_c1
until [ -f $R/full/DONE_0of2 ] && [ -f $R/full/DONE_1of2 ]; do sleep 20; done
$PY $R/run/trk_dump_c1.py --limit 100 --shard 0/1 --out $R/det > $R/run/det.log 2>&1
$PY $R/run/trk_verify_c1.py --full $R/full --det $R/det --out $R/verify --trk20 E:/Projects/TanitAD-artifacts/trkscore/work/trk_c1/trk_c1.npz > $R/run/verify.log 2>&1
echo GATE_FINISHED >> $R/run/verify.log
