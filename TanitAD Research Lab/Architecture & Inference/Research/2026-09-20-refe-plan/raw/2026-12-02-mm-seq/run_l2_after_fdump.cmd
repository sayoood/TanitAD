@echo off
rem MM 2026-12-02 ~19:55Z: Level 2 training waits for the forecast dump (mm/seq/l2_after_fdump.sh). Detach via WMI (CMDFILE = this file).
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/mm/seq/l2_after_fdump.sh >> E:\Projects\TanitAD-artifacts\mm\seq\l2_after_fdump_stdout.log 2>&1 < NUL
