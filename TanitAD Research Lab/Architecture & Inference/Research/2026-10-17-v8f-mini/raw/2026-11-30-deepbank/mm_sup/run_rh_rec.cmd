@echo off
cd /d C:\Users\Admin\deepbank\sup
set CUDA_VISIBLE_DEVICES=-1
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead/run_rh_rec.py < NUL > C:\Users\Admin\deepbank\sup\rh_rec.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\sup\rh_rec.rc
