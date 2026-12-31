@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\kit14\prelaunch_bsm.py < NUL >> C:\Users\Admin\deepbank\bsm_prelaunch.out 2>&1
echo RC %ERRORLEVEL%> C:\Users\Admin\deepbank\bsm_prelaunch.rc
