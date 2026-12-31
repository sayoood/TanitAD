@echo off
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=
set FASTLOCK_POLL_S=0.05
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u F:\TanitAD-scratch\rollhist\deepbank\kit10\run_l2b_chain.py < NUL >> C:\Users\Admin\deepbank\l2b_chain.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\l2b_chain.rc
