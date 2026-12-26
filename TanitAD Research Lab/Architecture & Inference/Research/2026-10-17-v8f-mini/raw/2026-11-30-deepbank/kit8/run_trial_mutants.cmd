@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d C:\Users\Admin\t8kit_tmp
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u F:\TanitAD-scratch\rollhist\deepbank\kit8\run_t8_mutants.py --tmp C:/Users/Admin/t8kit_tmp/mut < NUL > C:\Users\Admin\t8kit_tmp\mutants.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\t8kit_tmp\mutants.rc
