@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
set BS_NR=F:/TanitAD-scratch/rollhist/deepbank/next_recov
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\bsr
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\bsr\run_bs_read_mutants.py < NUL > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bsr\mutants_run.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bsr\mutants_run.rc
