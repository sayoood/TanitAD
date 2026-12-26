@echo off
if not defined A186_KIT set "A186_KIT=F:\TanitAD-scratch\v8proof"
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I -B %A186_KIT%\anticopy\read2\ac_reads_driver_a186.py < NUL > C:\Users\Admin\v8proof_reads_a186\driver_a186.out 2>&1
