#!/usr/bin/env bash
# watch_add175.sh -- dev-box watcher for the ADD175 box-2 chain. Polls box 2 every 10 min over ssh and EXITS after printing ONE line:
#   EVENT STOP <text of D:/tanitad/encdist/STOP.txt>           the chain stopped itself (a control failed, projection over 8 GPU-h, disk guard, a step failed)
#   EVENT SMOKE <smoke_report.json summary>                    the smoke projection file appeared (s/step, projected GPU-h, within_8_gpu_h)
#   EVENT DONE <last chain.log line>                           done/ALL.done exists (finish with: python -I box2_chain_add175.py finish)
#   EVENT DEAD <why>                                           no live python of the chain and no DONE/STOP (died / box 2 rebooted / unreachable 3 polls in a row)
# Usage (the coordinator runs it, in the background):  bash watch_add175.sh [--once]   [POLL_S=600 override via env]
# The home layer was started with --no-poll, so nothing else polls. SMOKE is reported once, then the watcher keeps waiting only if started with --continue-after-smoke.
POLL_S=${POLL_S:-600}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
R=D:/tanitad/encdist
fails=0; seen_smoke=0
while true; do
  out=$($SSH "powershell -NoProfile -Command \"\$s=Test-Path $R/STOP.txt; \$d=Test-Path $R/done/ALL.done; \$m=Test-Path $R/run/smoke/smoke_report.json; \$p=@(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'box2_chain_add175' -or \$_.CommandLine -match 'encdist_(s0_frames|train|reencode|rows)' }).Count; \$b=(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('o'); \\\"S=\$s D=\$d M=\$m P=\$p B=\$b\\\"\"" 2>/dev/null | tr -d '\r' | grep "^S=")
  if [ -z "$out" ]; then
    fails=$((fails+1)); [ $fails -ge 3 ] && { echo "EVENT DEAD box 2 unreachable 3 polls in a row"; exit 0; }
  else
    fails=0
    s=$(echo "$out" | sed -E 's/.*S=([A-Za-z]+).*/\1/'); d=$(echo "$out" | sed -E 's/.*D=([A-Za-z]+).*/\1/')
    m=$(echo "$out" | sed -E 's/.*M=([A-Za-z]+).*/\1/'); p=$(echo "$out" | sed -E 's/.*P=([0-9]+).*/\1/')
    if [ "$s" = "True" ]; then echo "EVENT STOP $($SSH "type D:\\tanitad\\encdist\\STOP.txt" 2>/dev/null | tr -d '\r' | tail -3 | tr '\n' '|')"; exit 0; fi
    if [ "$d" = "True" ]; then echo "EVENT DONE $($SSH "powershell -NoProfile -Command \"Get-Content $R/logs/chain.log -Tail 1\"" 2>/dev/null | tr -d '\r')"; exit 0; fi
    if [ "$m" = "True" ] && [ $seen_smoke -eq 0 ]; then
      seen_smoke=1
      echo "EVENT SMOKE $($SSH "type D:\\tanitad\\encdist\\run\\smoke\\smoke_report.json" 2>/dev/null | tr -d '\r' | tr '\n' ' ' | cut -c1-600)"; exit 0
    fi
    if [ "$p" = "0" ]; then echo "EVENT DEAD no chain/encdist process on box 2 and no DONE or STOP (see logs/chain.log; a reboot or a kill)"; exit 0; fi
  fi
  [ "$1" = "--once" ] && { echo "EVENT NONE (once)"; exit 0; }
  sleep "$POLL_S"
done
