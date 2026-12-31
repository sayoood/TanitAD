@echo off
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=
set FASTLOCK_POLL_S=0.05
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u F:\TanitAD-scratch\rollhist\deepbank\kit11\run_bhd_chain.py < NUL >> C:\Users\Admin\deepbank\bhd_chain.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\bhd_chain.rc
