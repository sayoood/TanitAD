#!/bin/bash
# watch_b2chain.sh [smoke|runs] -- one EVENT line and exit: NOT-LAUNCHED, STOP, DONE, DEAD (no chain python on 2 polls 5 min apart), and with `smoke` also SMOKE_DONE
D=/f/TanitAD-scratch/v8proof/a185/b2port; MODE=${1:-smoke}; dead=0
until grep -q "RUNNING\|DONE\|STOP\|ZZB2PORT" $D/drive_b2port.out 2>/dev/null; do
  if grep -q "FAIL\|busy-held\|not done\|preflight rc [1-9]" $D/stage2.out 2>/dev/null; then echo "EVENT NOT-LAUNCHED $(grep -v '^\*\*' $D/stage2.out | tail -2)"; exit 0; fi; sleep 20; done
grep "ZZB2PORT" $D/drive_b2port.out && exit 0
cat > $D/b2poll.ps1 <<'PS'
$R='D:\tanitad\a185b2\run_a185b2'
if(Test-Path "$R\STOP.txt"){ 'STOP '+(Get-Content "$R\STOP.txt" -Raw).Substring(0,[Math]::Min(500,(Get-Content "$R\STOP.txt" -Raw).Length)) } elseif(Test-Path "$R\A185B2_CHAIN.DONE"){ 'DONE '+((Get-Content "$R\GPU_LEDGER.json" -Raw) -replace '\s+',' ') } else { $p=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'b2_a185_chain' }).Count; if($p -eq 0){'DEAD'} elseif(Test-Path "$R\SMOKE_DONE"){ 'SMOKE_DONE '+(Get-Content "$R\SMOKE_DONE" -Raw) } else {'WAIT'} }
PS
E=$(iconv -t UTF-16LE $D/b2poll.ps1 | base64 -w0)
while true; do
  o=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2 "powershell -NoProfile -EncodedCommand $E" < /dev/null 2>/dev/null | tr -d '\r' | grep -E "^(STOP|DONE|DEAD|SMOKE_DONE|WAIT)" | head -1)
  case "$o" in
    STOP*|DONE*) echo "EVENT $(date -u +%FT%TZ) $o"; exit 0;;
    SMOKE_DONE*) dead=0; [ "$MODE" = smoke ] && { echo "EVENT $(date -u +%FT%TZ) $o"; exit 0; };;
    DEAD) dead=$((dead+1)); [ $dead -ge 2 ] && { echo "EVENT $(date -u +%FT%TZ) DEAD chain process gone (reboot? rerun code/drive_b2port.sh)"; exit 0; };;
    WAIT) dead=0;;
  esac
  sleep 300
done
