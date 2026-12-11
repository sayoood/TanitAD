@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d F:\TanitAD-scratch\rollhist\deepbank\kit12\tmp
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I F:\TanitAD-scratch\rollhist\deepbank\kit12\run_bs_mutants.py --tmp F:/TanitAD-scratch/rollhist/deepbank/kit12/tmp/mut --workers 2 > F:\TanitAD-scratch\rollhist\deepbank\kit12\mutants_run.log 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\kit12\mutants_run.rc
