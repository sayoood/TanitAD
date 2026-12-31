@echo off
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/vagt/chain/run_vagt_chain.sh >> F:\vagt_run\logs\chain_stdout.log 2>&1 < NUL
