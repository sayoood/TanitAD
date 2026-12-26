@echo off
rem MM 2026-12-01: ENS1 GPU priority broker (ens_prio.py), started DETACHED via WMI (CreateFlags 0x08000200), stdin NUL, behind the commit gate.
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I E:\Projects\TanitAD-artifacts\mm\commitlog\cgate.py 1000 3600 -- "C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I E:\Projects\TanitAD-artifacts\mm\gpuprio\ens_prio.py >> E:\Projects\TanitAD-artifacts\mm\gpuprio\ens_prio_stdout.log 2>&1 < NUL
exit /b %ERRORLEVEL%
