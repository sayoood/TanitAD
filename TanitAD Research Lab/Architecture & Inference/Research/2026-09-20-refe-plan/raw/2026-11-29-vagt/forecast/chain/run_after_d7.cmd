@echo off
rem MM 2026-12-02: the forecast chain behind the D7 ordering wrapper (after_d7_then_fcst.sh). Detach via WMI (CMDFILE = this file).
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
set MINT_CPU=1
if not exist F:\vagt_fcst_run\logs mkdir F:\vagt_fcst_run\logs
if not exist F:\vagt_fcst_run\inputs mkdir F:\vagt_fcst_run\inputs
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/vagt/forecast/chain/after_d7_then_fcst.sh >> F:\vagt_fcst_run\logs\chain_stdout.log 2>&1 < NUL
