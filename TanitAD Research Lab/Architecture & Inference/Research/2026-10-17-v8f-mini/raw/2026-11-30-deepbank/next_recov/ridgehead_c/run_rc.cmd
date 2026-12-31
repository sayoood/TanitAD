@echo off
rem run_rc.cmd -- PREREG_RIDGEHEAD_C sequence (CPU only). Launch detached, e.g.:  C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I C:/Users/Admin/deepbank/sup/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_c/run_rc.cmd
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_c
if not exist F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_c\out mkdir F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_c\out
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I -X utf8 F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_c\run_rc.py < NUL > F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_c\out\run_rc.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_c\out\run_rc.cmd.rc
