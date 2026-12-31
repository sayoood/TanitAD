@echo off
cd /d C:\Users\Admin\deepbank\sup
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u C:\Users\Admin\deepbank\sup\early_read.py < NUL > C:\Users\Admin\deepbank\sup\early.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\sup\early.rc
