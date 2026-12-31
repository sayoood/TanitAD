@echo off
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\repr
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\repr\run_repr_t7.py < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\repr\run_repr_t7.out 2>&1
echo RC %ERRORLEVEL% >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\repr\run_repr_t7.out
