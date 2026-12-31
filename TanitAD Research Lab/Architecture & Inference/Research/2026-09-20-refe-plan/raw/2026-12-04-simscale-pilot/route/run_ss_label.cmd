@echo off
rem usage: run_ss_label.cmd <args to ss_label.py>   (dev box, CPU only, 1 thread)
set NAV=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896
set PK=F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan
set CUDA_VISIBLE_DEVICES=-1
set PYTHONPATH=%NAV%;%PK%/refe;%PK%/eval/instruments
set TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim
set NUPLAN_MAPS_ROOT=F:/Archive/devbox-C/navsim/data/maps
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
"C:/Users/Admin/navsim-crun/venv/Scripts/python.exe" "%~dp0ss_label.py" %*
