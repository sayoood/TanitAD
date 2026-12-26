@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u F:\TanitAD-scratch\rollhist\deepbank\kit3\run_t6_read_after.py < NUL >> C:\Users\Admin\deepbank\read_after.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\read_after.rc
