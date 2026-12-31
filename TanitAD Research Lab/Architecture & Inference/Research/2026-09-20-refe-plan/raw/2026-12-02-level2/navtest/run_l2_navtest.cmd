@echo off
rem LEVEL 2 navtest read chain launcher. Detach through the WMI recipe (CMDFILE = this file). It waits by itself for chain B's CHAIN.DONE; if L2_s0 is not CV-eligible it ends with a NULL-CV marker and never opens navtest.
rem PREREQ: F:\l2_run\inputs\PRECISION.json (chain B). Brake: F:\l2_run\inputs\HOLD.
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
if not exist F:\l2_run\navtest\logs mkdir F:\l2_run\navtest\logs
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/level2/navtest/l2_navtest_chain.sh >> F:\l2_run\navtest\logs\chain_stdout.log 2>&1 < NUL
