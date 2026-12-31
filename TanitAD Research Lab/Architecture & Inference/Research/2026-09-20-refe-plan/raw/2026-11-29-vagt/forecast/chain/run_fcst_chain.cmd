@echo off
rem VAGT-FORECAST chain launcher. Detach it through the WMI recipe (vagt/chain/wmi_launch.ps1.txt, CMDFILE = this file).
rem MINT runs on CPU (G-LIVE passed on CPU for VAGT; no GPU lock); the training takes the GPU lock. For a GPU-lock mint set MINT_CPU=0 below.
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
set MINT_CPU=1
if not exist F:\vagt_fcst_run\logs mkdir F:\vagt_fcst_run\logs
if not exist F:\vagt_fcst_run\inputs mkdir F:\vagt_fcst_run\inputs
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/vagt/forecast/chain/run_fcst_chain.sh >> F:\vagt_fcst_run\logs\chain_stdout.log 2>&1 < NUL
