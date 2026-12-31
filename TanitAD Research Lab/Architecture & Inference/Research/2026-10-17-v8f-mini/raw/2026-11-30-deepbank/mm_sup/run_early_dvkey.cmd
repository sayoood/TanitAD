@echo off
cd /d C:\Users\Admin\deepbank\sup
set CUDA_VISIBLE_DEVICES=-1
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:/TanitAD-scratch/rollhist/deepbank/next_recov/dvkey/run_dvkey.py --early < NUL > C:\Users\Admin\deepbank\sup\early_dvkey.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\sup\early_dvkey.rc
