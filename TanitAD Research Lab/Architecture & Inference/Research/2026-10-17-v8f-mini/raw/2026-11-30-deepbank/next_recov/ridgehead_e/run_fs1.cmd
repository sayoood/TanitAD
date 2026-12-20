@echo off
rem run_fs1.cmd -- PREREG_RE_FITSEED.md FIT-MOVES branch (CPU only). Launch detached:  C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I C:/Users/Admin/deepbank/sup/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead_e/run_fs1.cmd
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e
if not exist F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e\out\fs1 mkdir F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e\out\fs1
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I -X utf8 F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e\run_fs1.py < NUL >> F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e\out\fs1\run_fs1.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\ridgehead_e\out\fs1\run_fs1.cmd.rc
