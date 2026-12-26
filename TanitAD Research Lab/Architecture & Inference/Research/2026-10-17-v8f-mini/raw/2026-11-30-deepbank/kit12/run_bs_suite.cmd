@echo off
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\kit12\bs_suite.py run --workers 2 --only tests/test_v8f_along_sup.py < NUL >> F:\TanitAD-scratch\rollhist\deepbank\bs_suite.out 2>&1
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\kit12\bs_suite.py run --workers 2 < NUL >> F:\TanitAD-scratch\rollhist\deepbank\bs_suite.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\bs_suite.rc
