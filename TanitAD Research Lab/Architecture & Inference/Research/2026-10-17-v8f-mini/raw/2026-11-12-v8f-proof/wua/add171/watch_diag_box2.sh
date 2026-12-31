#!/bin/bash
# ADD171: watch diag171 on box 2 (launched 18:46:46Z), then pull its outputs md5-checked and release BOX2_BUSY.
# Short ssh polls every 120 s; stops on ZZDIAG-RC in the log, on a box-2 reboot, or after 4 h.
LOC=/c/Users/Admin/wua_work/add171/box2
mkdir -p "$LOC"
F='post-quantum|store now|openssh.com|upgraded'
r() { timeout 120 ssh -o ConnectTimeout=20 tanitad-box2 "$1" 2>&1 | grep -v -i -E "$F" | tr -d '\r'; }
boot0=$(r 'powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString(\"o\")"')
echo "$(date -u +%FT%TZ) watch start, box-2 boot $boot0"
end=$(( $(date +%s) + 4 * 3600 )); state=TIMEOUT
while [ "$(date +%s)" -lt "$end" ]; do
  sleep 120
  last=$(r 'powershell -NoProfile -Command "Get-Content D:\tanitad\add171\logs\diag171.log -Tail 3"')
  echo "$(date -u +%FT%TZ) $(echo "$last" | tail -1)"
  if echo "$last" | grep -q "ZZDIAG-RC"; then state=DONE; break; fi
  boot=$(r 'powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString(\"o\")"')
  if [ -n "$boot" ] && [ -n "$boot0" ] && [ "$boot" != "$boot0" ]; then state=REBOOT; break; fi
done
echo "$(date -u +%FT%TZ) state $state"
printf 'get /D:/tanitad/add171/logs/diag171.log %s/diag171.log\n-get /D:/tanitad/add171/out/DIAG_MID-DEP-8x20.json %s/\n-get /D:/tanitad/add171/out/DIAG_MID-CROP-8x20.json %s/\n-get /D:/tanitad/add171/out/DIAG_FAR-CROP-16x40.json %s/\n' "$LOC" "$LOC" "$LOC" "$LOC" > "$LOC/pull.sftp"
timeout 300 sftp -q -b "$LOC/pull.sftp" tanitad-box2 2>&1 | grep -v -i -E "$F"
rem=$(r 'powershell -NoProfile -Command "cd D:\tanitad\add171; Get-ChildItem out\*.json, logs\diag171.log | % { (Get-FileHash -Algorithm MD5 $_.FullName).Hash.ToLower() + \" \" + $_.Name }"')
ok=1
while read -r h n; do
  [ -z "$n" ] && continue
  l=$(md5sum "$LOC/$n" 2>/dev/null | cut -d' ' -f1)
  if [ "$l" = "$h" ]; then echo "md5 equal $n"; else echo "md5 DIFF $n remote $h local $l"; ok=0; fi
done <<< "$rem"
running=$(r 'powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"ProcessId=17740\" | Measure-Object).Count"')
echo "job pid 17740 alive: $running"
if [ "$state" = DONE ] || [ "$state" = REBOOT ]; then
  S=$(date -u +%Y%m%d_%H%M%S)
  mv /c/Users/Admin/box2_ship/BOX2_BUSY.txt "/c/Users/Admin/box2_ship/BOX2_BUSY.add171_diag171_queue-end_${S}.txt" && echo "$(date -u +%FT%TZ) BOX2_BUSY released"
fi
echo "ZZWATCH-$state md5ok=$ok $(date -u +%FT%TZ)"
