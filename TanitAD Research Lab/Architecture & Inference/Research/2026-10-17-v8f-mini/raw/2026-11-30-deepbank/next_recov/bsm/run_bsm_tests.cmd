@echo off
rem Waits for free commit >= 8 GiB (3 polls), then runs the BSM tests and mutants. Not launched by the build agent.
set CUDA_VISIBLE_DEVICES=-1
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I -X utf8 "F:\TanitAD-scratch\rollhist\deepbank\next_recov\bsm\run_bsm_tests.py" < NUL
