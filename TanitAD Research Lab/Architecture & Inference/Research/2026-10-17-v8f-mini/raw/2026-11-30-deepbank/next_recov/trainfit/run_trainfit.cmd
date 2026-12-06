@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
set TRAINFIT_LABEL_CACHE=F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainfit\tmp\labcache
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainfit
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainfit\trainfit.py --out F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainfit < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainfit\run_trainfit.out 2>&1
echo %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainfit\run.rc
echo done > F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainfit\TRAINFIT.done
