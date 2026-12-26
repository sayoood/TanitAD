@echo off
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d C:\Users\Admin\deepbank
call F:\TanitAD-scratch\rollhist\deepbank\kit12\run_bs_records.cmd
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\kit12\bs_suite.py run --workers 1 --only tests/test_v8f_t2bank.py < NUL >> F:\TanitAD-scratch\rollhist\deepbank\bs_suite.out 2>&1
cd /d F:\TanitAD-scratch\rollhist\deepbank\kit12\tmp
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\kit12\after_suite.py < NUL >> F:\TanitAD-scratch\rollhist\deepbank\kit12\after_suite.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\mm_bs\am1_redo.rc
