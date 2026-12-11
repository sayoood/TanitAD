@echo off
rem LEVEL 2 chain A (controls) launcher. Detach through the WMI recipe (vagt/chain/wmi_launch.ps1.txt, CMDFILE = this file, CreateFlags 0x08000200).
rem PREREQ: F:\l2_run\inputs\TIP_COMMIT holds the 40-hex commit (first line).  The controls take the GPU lock; run nothing else on the GPU.
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
if not exist F:\l2_run\logs mkdir F:\l2_run\logs
if not exist F:\l2_run\inputs mkdir F:\l2_run\inputs
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/level2/chain/l2_pre.sh >> F:\l2_run\logs\pre_stdout.log 2>&1 < NUL
