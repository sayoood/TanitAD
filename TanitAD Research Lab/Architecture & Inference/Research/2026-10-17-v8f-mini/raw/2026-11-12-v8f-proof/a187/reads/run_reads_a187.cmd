@echo off
if not defined A187_KIT set "A187_KIT=F:\TanitAD-scratch\v8proof"
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I -B %A187_KIT%\anticopy\read2\ac_reads_driver_a187.py < NUL > C:\Users\Admin\v8proof_reads_a187\driver_a187.out 2>&1
