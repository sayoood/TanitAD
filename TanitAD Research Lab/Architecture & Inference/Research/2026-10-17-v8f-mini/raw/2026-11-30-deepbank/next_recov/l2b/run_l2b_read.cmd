@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\l2b
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\l2b\run_l2b_read.py < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\l2b\run_l2b_read.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\l2b\run_l2b_read.rc
