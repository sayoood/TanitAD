@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONPATH=F:\Archive\devbox-C\navsim\navsim-3e8291bfa89ff247231e0227778840cd0a036896;C:\Users\Admin\navsim-crun\nuplan-devkit
cd /d E:\Projects\TanitAD-artifacts\agentlab\build
start "" /belownormal /wait /b C:\Users\Admin\navsim-crun\venv\Scripts\python.exe ctrl_obs.py 0 25 3 < NUL > ctrl_obs0.log 2>&1
start "" /belownormal /wait /b C:\Users\Admin\navsim-crun\venv\Scripts\python.exe ctrl_obs.py 1 25 3 < NUL > ctrl_obs1.log 2>&1
set PYTHONPATH=
start "" /belownormal /wait /b python ctrl_pkl.py 0 < NUL > ctrl_pkl0.log 2>&1
start "" /belownormal /wait /b python ctrl_pkl.py 1 < NUL > ctrl_pkl1.log 2>&1
echo controls_done > E:\Projects\TanitAD-artifacts\agentlab\CONTROLS_DONE
start "" /belownormal /wait /b python build_all.py < NUL > build.log 2>&1
start "" /belownormal /wait /b python finalize.py < NUL > finalize.log 2>&1
