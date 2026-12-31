@echo off
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
set L3_ROOT=C:/Users/Admin/lever3
cd /d F:\TanitAD-scratch\rollhist\lever3\kit
echo START %DATE% %TIME% > C:\Users\Admin\lever3\done_l3_loop.started
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I l3_chain_loop.py < NUL > C:\Users\Admin\lever3\done_l3_loop.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\lever3\done_l3_loop.rc
