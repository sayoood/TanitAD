@echo off
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainclip\run_trainclip.py --smoke < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainclip\run_trainclip_smoke.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\trainclip\run_trainclip_smoke.rc
