@echo off
rem ENS-MIN harness score + judged read (AMENDMENT_2_ENSMIN.md), started DETACHED via WMI (CreateFlags 0x08000200), stdin from NUL.
set "PATH=C:\Program Files\Git\usr\bin;C:\Program Files\Git\bin;%PATH%"
"C:\Program Files\Git\usr\bin\bash.exe" "E:/Projects/TanitAD-artifacts/ensscore/read/run_ensmin_score.sh" > "E:\Projects\TanitAD-artifacts\ensscore\read\ensmin_ens1\score_stdout.log" 2>&1 < NUL
exit /b %ERRORLEVEL%
