@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d C:\Users\Admin\t8kit_tmp
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u F:\TanitAD-scratch\rollhist\deepbank\kit8\dry_mint_plumbing_t8.py mutants clean < NUL > C:\Users\Admin\t8kit_tmp\drymut.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\t8kit_tmp\drymut.rc
