@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d F:\TanitAD-scratch\kit11_tmp
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I F:\TanitAD-scratch\rollhist\deepbank\kit11\dry_mint_plumbing_bhd.py mutants > F:\TanitAD-scratch\rollhist\deepbank\kit11\DRY_PLUMBING_BHD_MUTANTS.txt 2>&1
echo RC %ERRORLEVEL% >> F:\TanitAD-scratch\rollhist\deepbank\kit11\DRY_PLUMBING_BHD_MUTANTS.txt
