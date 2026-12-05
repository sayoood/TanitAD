@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7\t7_read_seq.py --wait-mem-s 172800 < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7\t7_read_seq.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\read7\t7_read_seq.rc
