@echo off
set PYTHONPATH=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896
set OMP_NUM_THREADS=1
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
start "" /B /LOW /WAIT C:\Users\Admin\navsim-crun\venv\Scripts\python.exe E:\Projects\TanitAD-artifacts\ncveto\nc_dump.py --shard 2/3 --out E:\Projects\TanitAD-artifacts\ncveto\full > E:\Projects\TanitAD-artifacts\ncveto\run\shard2.log 2>&1
