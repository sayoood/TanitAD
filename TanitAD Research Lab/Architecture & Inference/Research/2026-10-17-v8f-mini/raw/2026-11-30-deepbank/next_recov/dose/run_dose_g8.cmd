@echo off
rem run 3 of the D1 read: identical to run_dose.cmd except --start-gib 8.0 (ops memory gate, not pre-registered; 12.5 GiB stalled 25.5 h at 3.5-8.7 GiB free). Resumes: finished rollouts are skipped by T1_DONE.
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\dose
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\dose\run_dose.py --start-gib 8.0 < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\dose\run_dose.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\dose\run_dose.rc
