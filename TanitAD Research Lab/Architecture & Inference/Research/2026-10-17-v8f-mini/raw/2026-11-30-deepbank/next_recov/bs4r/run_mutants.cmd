@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
set BS4_NR=F:/TanitAD-scratch/rollhist/deepbank/next_recov
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\run_bs4_read_mutants.py < NUL > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\mutants_run.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\mutants_run.rc
