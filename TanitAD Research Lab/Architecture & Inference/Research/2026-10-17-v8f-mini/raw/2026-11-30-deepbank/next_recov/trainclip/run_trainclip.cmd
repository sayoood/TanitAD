@echo off
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainclip\run_trainclip.py %* < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainclip\run_trainclip.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainclip\run_trainclip.rc
