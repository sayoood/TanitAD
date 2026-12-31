@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d F:\TanitAD-scratch\rollhist\deepbank\kit12\tmp
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I F:\TanitAD-scratch\rollhist\deepbank\kit12\dry_mint_plumbing_bs.py green > F:\TanitAD-scratch\rollhist\deepbank\kit12\DRY_PLUMBING_BS_GREEN.txt 2>&1
echo RC %ERRORLEVEL% >> F:\TanitAD-scratch\rollhist\deepbank\kit12\DRY_PLUMBING_BS_GREEN.txt
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I F:\TanitAD-scratch\rollhist\deepbank\kit12\dry_mint_plumbing_bs.py mutants clean > F:\TanitAD-scratch\rollhist\deepbank\kit12\DRY_PLUMBING_BS_MUTANTS.txt 2>&1
echo RC %ERRORLEVEL% >> F:\TanitAD-scratch\rollhist\deepbank\kit12\DRY_PLUMBING_BS_MUTANTS.txt
