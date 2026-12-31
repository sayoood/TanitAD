@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\kit14\run_kit14_checks.py < NUL >> F:\TanitAD-scratch\rollhist\deepbank\kit14\checks_stdout.log 2>&1
echo RC %ERRORLEVEL%> F:\TanitAD-scratch\rollhist\deepbank\kit14\run_kit14_checks.rc
