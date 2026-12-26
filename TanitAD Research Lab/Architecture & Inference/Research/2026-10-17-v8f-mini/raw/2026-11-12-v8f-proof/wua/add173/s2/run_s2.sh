#!/bin/bash
# ADD173 stage 2 on box 2 (card section 8; modelled on run_mid173.sh, handoff HANDOFF_ADD173.md "Stage 2 launched").
# 1 wait for BOX2_BUSY.txt absent, 2 take it (noclobber), 3 ship the bundle (md5), 4 launch s2.cmd detached, 5 watch the log (stop on ZZRC or a box-2 reboot),
# 6 pull the outputs (md5), 7 release the lock, 8 delete D:/tanitad/add173s2 (literal) only when ZZRC 0 AND every result json was pulled, 9 assemble on the dev box.
SP=/f/TanitAD-scratch/v8proof/wua/add173/s2/ship
LOCK=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
LOC=/c/Users/Admin/wua_work/add173/s2box2
F='post-quantum|store now|openssh.com|upgraded'
r() { timeout 180 ssh -o ConnectTimeout=20 tanitad-box2 "$1" 2>&1 | grep -v -i -E "$F" | tr -d '\r'; }
ts() { date -u +%FT%TZ; }
mkdir -p "$LOC"
end=$(( $(date +%s) + 30 * 3600 ))
while true; do
  [ "$(date +%s)" -lt "$end" ] || { echo "$(ts) ZZS2-CHAIN-STOP lock wait over 30 h"; exit 2; }
  if [ ! -e "$LOCK" ]; then
    if ( set -o noclobber; echo "v8proof fork card ADD173 stage 2 (292 MID + 50 FAR train clips, CPU, ETA ~2 h) since $(ts). Do NOT launch box 2 jobs while this file exists." > "$LOCK" ) 2>/dev/null; then
      echo "$(ts) BOX2_BUSY taken"; break
    fi
  fi
  echo "$(ts) waiting for BOX2_BUSY to clear"; sleep 300
done
release() { mv "$LOCK" "/c/Users/Admin/box2_ship/BOX2_BUSY.add173_s2_queue-end_$(date -u +%Y%m%d_%H%M%S).txt" && echo "$(ts) BOX2_BUSY released"; }
fr=$(r 'powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024); (Get-PSDrive D).Free/1GB; Test-Path D:\tanitad\add173s2"')
echo "$(ts) box 2: $fr"
printf -- '-mkdir /D:/tanitad/add173s2\nput %s/s2.tar /D:/tanitad/add173s2/s2.tar\nput %s/s2.cmd /D:/tanitad/add173s2/s2.cmd\n' "$SP" "$SP" > "$LOC/push.sftp"
timeout 900 sftp -q -b "$LOC/push.sftp" tanitad-box2 2>&1 | grep -v -i -E "$F"
rm5=$(r 'powershell -NoProfile -Command "(Get-FileHash -Algorithm MD5 D:\tanitad\add173s2\s2.tar).Hash.ToLower()"')
lo5=$(cat "$SP/s2.tar.md5")
echo "$(ts) bundle md5 remote $rm5 local $lo5"
[ "$rm5" = "$lo5" ] || { echo "$(ts) ZZS2-CHAIN-STOP bundle md5"; release; exit 3; }
r 'cmd /c "cd /d D:\tanitad\add173s2 && tar -xf s2.tar && mkdir out logs && echo untar ok"'
boot0=$(r 'powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString(\"o\")"')
r 'powershell -NoProfile -File D:\tanitad\launch.ps1 -Job D:\tanitad\add173s2\s2.cmd -Log D:\tanitad\add173s2\logs\s2.log'
echo "$(ts) launched; boot $boot0"
end=$(( $(date +%s) + 10 * 3600 )); state=TIMEOUT
while [ "$(date +%s)" -lt "$end" ]; do
  sleep 180
  last=$(r 'powershell -NoProfile -Command "Get-Content D:\tanitad\add173s2\logs\s2.log -Tail 2"')
  echo "$(ts) $(echo "$last" | tail -1 | cut -c1-200)"
  if echo "$last" | grep -q "ZZRC 0"; then state=DONE; break; fi
  if echo "$last" | grep -q "ZZRC"; then state=FAIL; break; fi
  boot=$(r 'powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString(\"o\")"')
  if [ -n "$boot" ] && [ -n "$boot0" ] && [ "$boot" != "$boot0" ]; then state=REBOOT; break; fi
done
echo "$(ts) state $state"
printf -- 'get /D:/tanitad/add173s2/logs/s2.log %s/s2.log\n-get /D:/tanitad/add173s2/out/ARM173_MID-DEP-8x20.json %s/\n-get /D:/tanitad/add173s2/out/ARM173_FAR-DEP-8x20.json %s/\n-get /D:/tanitad/add173s2/out/ARM_MID-DEP-8x20.json %s/\n-get /D:/tanitad/add173s2/out/ARM_FAR-DEP-8x20.json %s/\n-get /D:/tanitad/add173s2/out/REPRO173_S2.json %s/\n-get /D:/tanitad/add173s2/work/PULL2.json %s/\n' "$LOC" "$LOC" "$LOC" "$LOC" "$LOC" "$LOC" "$LOC" > "$LOC/pull.sftp"
timeout 300 sftp -q -b "$LOC/pull.sftp" tanitad-box2 2>&1 | grep -v -i -E "$F"
rem=$(r 'powershell -NoProfile -Command "Get-ChildItem D:\tanitad\add173s2\out\*.json, D:\tanitad\add173s2\work\PULL2.json, D:\tanitad\add173s2\logs\s2.log -ErrorAction SilentlyContinue | % { (Get-FileHash -Algorithm MD5 $_.FullName).Hash.ToLower() + \" \" + $_.Name }"')
ok=1
while read -r h n; do
  [ -z "$n" ] && continue
  l=$(md5sum "$LOC/$n" 2>/dev/null | cut -d' ' -f1)
  if [ "$l" = "$h" ]; then echo "md5 equal $n"; else echo "md5 DIFF $n"; ok=0; fi
done <<< "$rem"
size=$(r 'powershell -NoProfile -Command "(Get-ChildItem D:\tanitad\add173s2 -Recurse -File | Measure-Object -Sum Length | % { $_.Count.ToString() + \" files \" + $_.Sum })"')
release
for n in ARM173_MID-DEP-8x20.json ARM173_FAR-DEP-8x20.json REPRO173_S2.json PULL2.json; do [ -s "$LOC/$n" ] || ok=0; done
if [ "$ok" = 1 ] && [ "$state" = DONE ]; then
  r 'powershell -NoProfile -Command "Remove-Item -LiteralPath D:\tanitad\add173s2 -Recurse -Force; Test-Path -LiteralPath D:\tanitad\add173s2"' | sed "s/^/$(ts) D:\/tanitad\/add173s2 deleted ($size); exists: /"
  cd /f/TanitAD-scratch/v8proof/wua/add173/s2 && PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 /c/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I /e/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 5632 1800 -- /c/Users/Admin/venvs/tanitad/Scripts/python.exe -I assemble173_s2.py "$LOC" > "$LOC/assemble_s2.log" 2>&1; echo "$(ts) assemble rc $?"
else
  echo "$(ts) D:/tanitad/add173s2 kept for diagnosis ($size)"
fi
echo "ZZS2-CHAIN-$state md5ok=$ok $(ts)"
