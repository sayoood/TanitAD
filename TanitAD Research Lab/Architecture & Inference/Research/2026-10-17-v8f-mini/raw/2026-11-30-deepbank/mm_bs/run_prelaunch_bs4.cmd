@echo off
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\mm_bs\prelaunch_bs4.py < NUL >> C:\Users\Admin\deepbank\bs4_prelaunch.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\bs4_prelaunch.rc
