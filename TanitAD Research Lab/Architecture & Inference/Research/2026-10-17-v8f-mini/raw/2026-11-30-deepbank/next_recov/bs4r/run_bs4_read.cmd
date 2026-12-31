@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\run_bs4_read.py --start-gib 8.5 --kill-gib 3.5 < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\run_bs4_read.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\run_bs4_read.rc
