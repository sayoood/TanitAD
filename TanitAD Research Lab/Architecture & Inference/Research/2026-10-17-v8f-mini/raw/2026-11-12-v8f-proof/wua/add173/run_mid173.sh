#!/bin/bash
# ADD173 stage 1 MID-DEP on box 2 (card section 10; HANDOFF_ADD173.md "Next: stage 1 MID-DEP on box 2").
# 1 wait for BOX2_BUSY.txt absent (ADD172), 2 take it (noclobber), 3 ship the bundle (md5), 4 launch mid173.cmd detached,
# 5 watch the log (stop on ZZRC or a box-2 reboot), 6 pull the outputs (md5), 7 release the lock, 8 delete D:/tanitad/add173 (literal), 9 assemble on the dev box.
SP=/c/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/e037e47f-4168-4bbf-bd23-aa07650fdde2/scratchpad/b2ship173
LOCK=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
LOC=/c/Users/Admin/wua_work/add173/box2
F='post-quantum|store now|openssh.com|upgraded'
r() { timeout 180 ssh -o ConnectTimeout=20 tanitad-box2 "$1" 2>&1 | grep -v -i -E "$F" | tr -d '\r'; }
ts() { date -u +%FT%TZ; }
mkdir -p "$LOC"
end=$(( $(date +%s) + 30 * 3600 ))
while true; do
  [ "$(date +%s)" -lt "$end" ] || { echo "$(ts) ZZMID173-CHAIN-STOP lock wait over 30 h"; exit 2; }
  if [ ! -e "$LOCK" ]; then
    if ( set -o noclobber; echo "v8proof fork card ADD173 job mid173 (stage 1 MID-DEP + learning curve, CPU, ETA ~4 h) since $(ts). Do NOT launch box 2 jobs while this file exists." > "$LOCK" ) 2>/dev/null; then
      echo "$(ts) BOX2_BUSY taken"; break
    fi
  fi
  echo "$(ts) waiting for BOX2_BUSY to clear"; sleep 300
done
release() { mv "$LOCK" "/c/Users/Admin/box2_ship/BOX2_BUSY.add173_mid173_queue-end_$(date -u +%Y%m%d_%H%M%S).txt" && echo "$(ts) BOX2_BUSY released"; }
fr=$(r 'powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024); (Get-PSDrive D).Free/1GB; Test-Path D:\tanitad\add173"')
echo "$(ts) box 2: $fr"
printf -- '-mkdir /D:/tanitad/add173\nput %s/mid173.tar /D:/tanitad/add173/mid173.tar\nput %s/mid173.cmd /D:/tanitad/add173/mid173.cmd\n' "$SP" "$SP" > "$LOC/push.sftp"
timeout 900 sftp -q -b "$LOC/push.sftp" tanitad-box2 2>&1 | grep -v -i -E "$F"
rm5=$(r 'powershell -NoProfile -Command "(Get-FileHash -Algorithm MD5 D:\tanitad\add173\mid173.tar).Hash.ToLower()"')
lo5=$(cat "$SP/mid173.tar.md5")
echo "$(ts) bundle md5 remote $rm5 local $lo5"
[ "$rm5" = "$lo5" ] || { echo "$(ts) ZZMID173-CHAIN-STOP bundle md5"; release; exit 3; }
r 'cmd /c "cd /d D:\tanitad\add173 && tar -xf mid173.tar && mkdir out logs && echo untar ok"'
boot0=$(r 'powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString(\"o\")"')
r 'powershell -NoProfile -File D:\tanitad\launch.ps1 -Job D:\tanitad\add173\mid173.cmd -Log D:\tanitad\add173\logs\mid173.log'
echo "$(ts) launched; boot $boot0"
end=$(( $(date +%s) + 10 * 3600 )); state=TIMEOUT
while [ "$(date +%s)" -lt "$end" ]; do
  sleep 180
  last=$(r 'powershell -NoProfile -Command "Get-Content D:\tanitad\add173\logs\mid173.log -Tail 2"')
  echo "$(ts) $(echo "$last" | tail -1 | cut -c1-200)"
  if echo "$last" | grep -q "ZZRC 0"; then state=DONE; break; fi
  if echo "$last" | grep -q "ZZRC"; then state=FAIL; break; fi
  boot=$(r 'powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString(\"o\")"')
  if [ -n "$boot" ] && [ -n "$boot0" ] && [ "$boot" != "$boot0" ]; then state=REBOOT; break; fi
done
echo "$(ts) state $state"
printf -- 'get /D:/tanitad/add173/logs/mid173.log %s/mid173.log\n-get /D:/tanitad/add173/out/ARM173_MID-DEP-8x20.json %s/\n-get /D:/tanitad/add173/out/ARM_MID-DEP-8x20.json %s/\n-get /D:/tanitad/add173/work/PULL.json %s/\n' "$LOC" "$LOC" "$LOC" "$LOC" > "$LOC/pull.sftp"
timeout 300 sftp -q -b "$LOC/pull.sftp" tanitad-box2 2>&1 | grep -v -i -E "$F"
rem=$(r 'powershell -NoProfile -Command "Get-ChildItem D:\tanitad\add173\out\*.json, D:\tanitad\add173\work\PULL.json, D:\tanitad\add173\logs\mid173.log -ErrorAction SilentlyContinue | % { (Get-FileHash -Algorithm MD5 $_.FullName).Hash.ToLower() + \" \" + $_.Name }"')
ok=1
while read -r h n; do
  [ -z "$n" ] && continue
  l=$(md5sum "$LOC/$n" 2>/dev/null | cut -d' ' -f1)
  if [ "$l" = "$h" ]; then echo "md5 equal $n"; else echo "md5 DIFF $n"; ok=0; fi
done <<< "$rem"
size=$(r 'powershell -NoProfile -Command "(Get-ChildItem D:\tanitad\add173 -Recurse -File | Measure-Object -Sum Length | % { $_.Count.ToString() + \" files \" + $_.Sum })"')
release
[ -s "$LOC/ARM173_MID-DEP-8x20.json" ] || ok=0
if [ "$ok" = 1 ] && [ "$state" = DONE ]; then
  r 'powershell -NoProfile -Command "Remove-Item -LiteralPath D:\tanitad\add173 -Recurse -Force; Test-Path -LiteralPath D:\tanitad\add173"' | sed "s/^/$(ts) D:\/tanitad\/add173 deleted ($size); exists: /"
  cp "$LOC/ARM173_MID-DEP-8x20.json" "$LOC/ARM_MID-DEP-8x20.json" /c/Users/Admin/wua_work/add173/
  cd /f/TanitAD-scratch/v8proof/wua/add173 && PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 /c/Users/Admin/venvs/tanitad/Scripts/python.exe -I train173.py --assemble > /c/Users/Admin/wua_work/add173/logs/assemble_s1.log 2>&1; echo "$(ts) assemble rc $?"
else
  echo "$(ts) D:/tanitad/add173 kept for diagnosis ($size)"
fi
echo "ZZMID173-CHAIN-$state md5ok=$ok $(ts)"
