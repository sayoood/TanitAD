@echo off
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/vdactrk/hc40hook/run_hc40_hook.sh >> F:\vdactrk_run\logs\hc40_stdout.log 2>&1 < NUL
