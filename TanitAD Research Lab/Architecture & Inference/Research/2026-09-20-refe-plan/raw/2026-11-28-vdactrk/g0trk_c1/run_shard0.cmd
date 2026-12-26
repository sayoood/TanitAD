@echo off
set PYTHONPATH=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896
set OMP_NUM_THREADS=1
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
start "" /B /LOW /WAIT C:\Users\Admin\navsim-crun\venv\Scripts\python.exe F:\vdactrk_trk_c1\run\trk_dump_c1.py --shard 0/2 --out F:\vdactrk_trk_c1\full > F:\vdactrk_trk_c1\run\shard0.log 2>&1
