@echo off
rem MM 2026-12-01 ~08:20Z: ENS1 hold extension (ens_prio_ext.py): adopts the ens_prio.py hold and keeps it for ENS1 until 13:00Z. WMI detached, stdin NUL.
"C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I E:\Projects\TanitAD-artifacts\mm\gpuprio\ens_prio_ext.py >> E:\Projects\TanitAD-artifacts\mm\gpuprio\ens_prio_ext_stdout.log 2>&1 < NUL
exit /b %ERRORLEVEL%
