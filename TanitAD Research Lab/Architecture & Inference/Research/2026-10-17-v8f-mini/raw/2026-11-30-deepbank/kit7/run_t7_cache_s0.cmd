@echo off
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u F:\TanitAD-scratch\rollhist\deepbank\kit7\t7_cache.py s0 < NUL >> C:\Users\Admin\deepbank\t7_cache_s0.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\t7_cache_s0.rc
