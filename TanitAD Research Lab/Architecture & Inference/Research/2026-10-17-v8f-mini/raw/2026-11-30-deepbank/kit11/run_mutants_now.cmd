@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d F:\TanitAD-scratch\kit11_tmp
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I F:\TanitAD-scratch\rollhist\deepbank\kit11\run_bhd_mutants.py --tmp F:/TanitAD-scratch/kit11_tmp/mut > F:\TanitAD-scratch\rollhist\deepbank\kit11\mutants_run.log 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\kit11\mutants_run.rc
