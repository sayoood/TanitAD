@echo off
rem MM 2026-12-06: AMENDMENT_1_SSPOOL relabel chain (label 2 shards, DET, write, check). Log relabel_chain.log, markers folder.
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/simscale/relabel/relabel_chain.sh > "E:\Projects\TanitAD-artifacts\simscale\relabel\logs\chain_stdout.log" 2>&1
