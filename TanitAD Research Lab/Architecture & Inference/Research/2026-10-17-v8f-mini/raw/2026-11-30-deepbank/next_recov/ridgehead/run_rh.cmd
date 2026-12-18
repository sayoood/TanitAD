@echo off
rem run_rh.cmd -- PREREG_RIDGEHEAD sequence (CPU only). Launch detached, e.g.:  wmic process call create "cmd /c F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead\run_rh.cmd" (CREATE_NO_WINDOW, stdin from NUL as in the other drivers)
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I -X utf8 F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead\run_rh.py < NUL > F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead\out\run_rh.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead\out\run_rh.cmd.rc
