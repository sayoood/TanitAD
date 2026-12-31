@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\statepart3
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\statepart3\run_statepart3.py --wait-mem-s 172800 < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\statepart3\statepart3_seq.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\statepart3\statepart3_seq.rc
