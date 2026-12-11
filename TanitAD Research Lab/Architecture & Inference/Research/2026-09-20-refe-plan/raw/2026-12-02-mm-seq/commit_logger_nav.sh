#!/usr/bin/env bash
# MM 2026-12-03 ~21:00Z. 60-second commit logger for the Level 2 NAVTEST read stages (seam, ARMS, SCORE, READ), so their peaks are MEASURED.
# The 2-minute logger (commit_logger.sh) stops at chain B's CHAIN.DONE, before these stages run.
# Same sampler (sample.ps1.txt): UTC time, commit free MB, the 6 largest python processes as pid:privMB:startHHMMZ:cmd-head.
# Idle until chain B ends (F:/l2_run/markers/CHAIN.DONE); stops on chain B CHAIN.FAILED, on navtest CHAIN.DONE | NULL_CV.DONE | CHAIN.FAILED,
# or 96 h after launch. Stage times for attribution: F:/l2_run/navtest/logs and the chain's say() lines.
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
END=$(( $(date +%s) + 96*3600 ))
BM=F:/l2_run/markers; NM=F:/l2_run/navtest/markers
until [ -f $BM/CHAIN.DONE ]; do
  [ -f $BM/CHAIN.FAILED ] && exit 0
  [ $(date +%s) -ge $END ] && exit 0
  sleep 120
done
OUT=E:/Projects/TanitAD-artifacts/mm/commitlog/commit_nav_$(date -u +%Y%m%dT%H%M).tsv
while [ $(date +%s) -lt $END ]; do
  powershell -NoProfile -Command - < E:/Projects/TanitAD-artifacts/mm/commitlog/sample.ps1.txt >> "$OUT" 2>/dev/null
  [ -f $NM/CHAIN.DONE ] || [ -f $NM/NULL_CV.DONE ] || [ -f $NM/CHAIN.FAILED ] && break
  sleep 60
done
