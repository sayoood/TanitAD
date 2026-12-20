@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\bsmr
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\bsmr\run_bsmr_tests.py < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\bsmr\tests_stdout.log 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bsmr\run_bsmr_tests.rc
