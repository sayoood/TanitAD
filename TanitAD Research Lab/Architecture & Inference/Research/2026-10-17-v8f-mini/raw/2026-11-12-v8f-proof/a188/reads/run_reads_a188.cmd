@echo off
if not defined A188_KIT set "A188_KIT=F:\TanitAD-scratch\v8proof"
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I -B %A188_KIT%\anticopy\read2\ac_reads_driver_a188.py < NUL > C:\Users\Admin\v8proof_reads_a188\driver_a188.out 2>&1
