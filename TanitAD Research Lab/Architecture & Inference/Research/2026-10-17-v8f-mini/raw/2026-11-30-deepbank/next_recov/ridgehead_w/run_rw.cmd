@echo off
rem run_rw.cmd -- PREREG_RIDGEHEAD_W sequence (CPU only). Launch detached, e.g.:  C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I C:/Users/Admin/deepbank/sup/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_w/run_rw.cmd
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_w
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I -X utf8 F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_w\run_rw.py < NUL > F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_w\out\run_rw.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_w\out\run_rw.cmd.rc
