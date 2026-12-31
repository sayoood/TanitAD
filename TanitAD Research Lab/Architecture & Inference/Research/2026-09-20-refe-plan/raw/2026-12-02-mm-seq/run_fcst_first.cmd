@echo off
rem MM 2026-12-02 ~19:15Z: the FORECAST-FIRST ordering rule (mm/seq/fcst_first.sh). Detach via WMI (CMDFILE = this file).
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/mm/seq/fcst_first.sh >> E:\Projects\TanitAD-artifacts\mm\seq\fcst_first_stdout.log 2>&1 < NUL
