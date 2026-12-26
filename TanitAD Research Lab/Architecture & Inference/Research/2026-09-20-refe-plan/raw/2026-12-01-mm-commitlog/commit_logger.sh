#!/usr/bin/env bash
# MM 2026-11-30: 2-minute commit logger on the dev box, so a training death can be attributed (memory devbox-commit-limit-oom).
# One line per sample (sample.ps1.txt): UTC time, commit free MB, the 6 largest python processes as pid:privMB:startHHMMZ:cmd-head.
# Stops on its own when both chains are DONE, or after 48 h.
OUT=E:/Projects/TanitAD-artifacts/mm/commitlog/commit_$(date -u +%Y%m%dT%H%M).tsv
END=$(( $(date +%s) + 48*3600 ))
while [ $(date +%s) -lt $END ]; do
  [ -f F:/vagt_run/markers/CHAIN.DONE ] && [ -f F:/vdactrk_run/markers/CHAIN.DONE ] && break
  powershell -NoProfile -Command - < E:/Projects/TanitAD-artifacts/mm/commitlog/sample.ps1.txt >> "$OUT" 2>/dev/null
  sleep 120
done
