@echo off
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u F:\TanitAD-scratch\rollhist\deepbank\kit3\run_t6_prelaunch.py < NUL >> C:\Users\Admin\deepbank\prelaunch.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\prelaunch.rc
