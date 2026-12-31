@echo off
rem MM 2026-12-06: SSPOOL rows 2-3 chain (waits for disk, pulls, labels). Log: chain.log, markers folder.
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/simscale/labelrun/ss_label_chain.sh > "E:\Projects\TanitAD-artifacts\simscale\labelrun\logs\chain_stdout.log" 2>&1
