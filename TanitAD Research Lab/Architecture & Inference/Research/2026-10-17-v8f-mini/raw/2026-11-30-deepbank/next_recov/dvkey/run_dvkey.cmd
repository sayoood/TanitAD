@echo off
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\next_recov\dvkey\run_dvkey.py < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\dvkey\run_dvkey.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\dvkey\run_dvkey.rc
