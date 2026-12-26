@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
cd /d C:\Users\Admin\deepbank
echo START %DATE% %TIME% > C:\Users\Admin\deepbank\db_chain.started
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u F:\TanitAD-scratch\rollhist\deepbank\kit2\db_bank_chain.py < NUL >> C:\Users\Admin\deepbank\db_chain.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\db_chain.rc
