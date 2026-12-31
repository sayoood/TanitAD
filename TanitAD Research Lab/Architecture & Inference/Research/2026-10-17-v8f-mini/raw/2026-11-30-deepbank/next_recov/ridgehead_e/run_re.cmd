@echo off
rem run_re.cmd -- PREREG_RIDGEHEAD_E sequence (CPU only). Launch detached, e.g.:  C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I C:/Users/Admin/deepbank/sup/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_e/run_re.cmd
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e
if not exist F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e\out mkdir F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e\out
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I -X utf8 F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e\run_re.py < NUL > F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e\out\run_re.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e\out\run_re.cmd.rc
