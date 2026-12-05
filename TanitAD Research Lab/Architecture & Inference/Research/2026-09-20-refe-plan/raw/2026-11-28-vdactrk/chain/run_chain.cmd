@echo off
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/vdactrk/chain/run_vdt_chain.sh >> F:\vdactrk_run\logs\chain_stdout.log 2>&1 < NUL
