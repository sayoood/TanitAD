@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
set T7_CHECKER_PATH=F:/TanitAD-scratch/rollhist/deepbank/kit8/dscale10k_check_t8.py
cd /d C:\Users\Admin\t8kit_tmp
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -m pytest -q -p no:cacheprovider F:/TanitAD-scratch/rollhist/deepbank/kit7/test_t7_gate.py --basetemp=C:/Users/Admin/t8kit_tmp/bt_t7 < NUL > C:\Users\Admin\t8kit_tmp\t7gate.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\t8kit_tmp\t7gate.rc
