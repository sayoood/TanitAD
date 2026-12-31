@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
set BHD_NR=F:/TanitAD-scratch/rollhist/deepbank/next_recov
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\bhd
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\bhd\run_bhd_mutants.py < NUL > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bhd\mutants_run.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bhd\mutants_run.rc
