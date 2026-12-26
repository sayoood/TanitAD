@echo off
rem LEVEL 2 chain B (training + OOF + selection) launcher. Detach through the WMI recipe (CMDFILE = this file). It waits by itself for the forecast-head CHAIN.DONE and l2_pre's markers.
rem PREREQ: F:\l2_run\inputs\TIP_COMMIT.  Optional: set L2_MINT_EARLY=1 below to mint right after the controls (CPU only), before the forecast heads end.
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
set L2_MINT_EARLY=1
rem MM 2026-12-04: CUDA caching allocator OFF. With caching on, reserved grew to 7.9 GB > 7.1 GB free and WDDM spilled (~113 s/step); OFF = ~20 s/step, no spill (mm/l2mem/memprobe_nocache.json). No argv/code change.
set PYTORCH_NO_CUDA_MEMORY_CACHING=1
if not exist F:\l2_run\logs mkdir F:\l2_run\logs
if not exist F:\l2_run\inputs mkdir F:\l2_run\inputs
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/level2/chain/l2_train_chain.sh >> F:\l2_run\logs\train_stdout.log 2>&1 < NUL
