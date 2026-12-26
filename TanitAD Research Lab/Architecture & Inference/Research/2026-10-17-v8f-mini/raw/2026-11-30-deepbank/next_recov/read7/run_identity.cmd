@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7\r7_identity_run.py < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7\run_identity.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7\run_identity.rc
if not "%ERRORLEVEL%"=="0" exit /b %ERRORLEVEL%
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7\r7_identity_run.py --mutant < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7\run_identity.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7\run_mutant.rc
