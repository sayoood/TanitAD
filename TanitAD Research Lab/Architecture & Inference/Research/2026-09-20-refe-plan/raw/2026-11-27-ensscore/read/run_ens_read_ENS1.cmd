@echo off
rem ENS1 vs C1 read pipeline, started DETACHED via WMI (CreateFlags 0x08000200), stdin from NUL.
set "PATH=C:\Program Files\Git\usr\bin;C:\Program Files\Git\bin;%PATH%"
"C:\Program Files\Git\usr\bin\bash.exe" "E:/Projects/TanitAD-artifacts/ensscore/read/run_ens_read.sh" ENS1 > "E:\Projects\TanitAD-artifacts\ensscore\read\out\chain_stdout_ENS1.log" 2>&1 < NUL
exit /b %ERRORLEVEL%
