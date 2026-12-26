#!/usr/bin/env bash
# drive_headconst_resume.sh -- card ADD154 amendment 1: drive_headconst.sh died silently after chunk 1 (last line 2026-11-28T14:40:34Z, no STOP/DONE marker).
# This resumes it: chunk 2 (job headconst_r2 = --skip-runs 6 --max-runs 12, seed 1) and chunk 3 (headconst_r3 = --skip-runs 12 --max-runs 18, seed 2), each after
# C:/Users/Admin/box2_ship/BOX2_BUSY.txt is absent 15 consecutive minutes (2 between its own chunks); per run: pull, sha256 verify against box 2, delete the box-2
# copy by literal path (logged). Then reads_headconst.sh. Markers: ZZRESUME-STOP <why>, ZZRESUME-DONE (then the reads' ZZREADS-DONE / ZZREADS-STOP).
set -u
CH=/f/TanitAD-scratch/v8proof/rhacc10k/chain
HK=/f/TanitAD-scratch/v8proof/rulefc/hk
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
SB=C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/45c4355c-2638-43ea-b0d4-0de804f005e0/scratchpad/sb_resume.txt
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stop() { echo "ZZRESUME-STOP $1 $(ts)"; exit 2; }
T0=$(date +%s)
waitfree() {
  local free=0
  while [ "$free" -lt "$1" ]; do
    [ $(( $(date +%s) - T0 )) -gt 50400 ] && stop "gave-up-waiting"
    if [ -f "$M" ]; then free=0; else free=$((free + 1)); fi
    sleep 60
  done
}
runjob() {
  local w=$2
  while :; do
    waitfree "$w"
    echo "$(ts) launch $1"
    bash "$CH/chain_rhacc.sh" "$1" rhacc10k > "$CH/chain_$1.out" 2>&1
    local last; last=$(tail -n 1 "$CH/chain_$1.out")
    echo "$(ts) $1: $last"
    case "$last" in *busy-held*) w=15 ;; *queue-end*) return 0 ;; *) stop "$1 $last" ;; esac
  done
}
b2hash() {
  $SSH "powershell -NoProfile -Command \"\$r='$1'; Get-ChildItem -LiteralPath \$r -Recurse -File | ForEach-Object { (Get-FileHash -Algorithm SHA256 -LiteralPath \$_.FullName).Hash.ToLower() + ' ' + \$_.FullName.Substring(\$r.Length + 1).Replace('\\','/') }\"" 2>/dev/null | tr -d '\r'
}
echo "$(ts) resume start pid $$"
W=15
for J in r2 r3; do
  m=1; [ "$J" = r3 ] && m=2
  runjob "headconst_$J" "$W"; W=2
  s=$($SSH "powershell -NoProfile -Command \"if (Test-Path D:/tanitad/rhacc10k/STOP.txt) { 'STOP ' + (Get-Content D:/tanitad/rhacc10k/STOP.txt) } else { 'NOSTOP' }\"" 2>/dev/null | tr -d '\r')
  [ "$s" = "NOSTOP" ] || stop "queue $s"
  for arm in H_RQ50KKH H_RQ50KKH_P30 H_RQ50KM1 H_RQ50KM1_P30 H_RQ50KHB H_RQ50KHB_P30; do
    k="${arm}_s$m"; dst="$HK/pull"; [[ "$arm" == *_P30 ]] && dst="$HK/pullp30"
    [ -e "$dst/$k" ] && stop "exists $dst/$k"
    printf 'get -r /D:/tanitad/rhacc10k/runs/%s %s/%s\n' "$k" "$dst" "$k" > "$SB"
    sftp -b "$SB" -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 || stop "pull $k"
    b2hash "D:\\tanitad\\rhacc10k\\runs\\$k" > "$dst/$k.box2sha.txt"
    v=$("$PY" -I -B "$HK/verify_pull.py" "$dst/$k.box2sha.txt" "$dst/$k"); echo "$(ts) $k $v"
    [[ "$v" == VERIFY-OK* ]] || stop "verify $k"
    o=$($SSH "powershell -NoProfile -Command \"\$p='D:\\tanitad\\rhacc10k\\runs\\$k'; \$s=(Get-ChildItem -LiteralPath \$p -Recurse -File | Measure-Object -Sum Length).Sum; Remove-Item -LiteralPath \$p -Recurse -Force; \$p + ' ' + \$s + ' bytes removed=' + (-not (Test-Path -LiteralPath \$p))\"" 2>/dev/null | tr -d '\r')
    echo "$(ts) DELETED-ON-BOX2 $o"
  done
done
echo "ZZRESUME-DONE $(ts)"
bash "$CH/reads_headconst.sh" > "$CH/reads_headconst.out" 2>&1
tail -n 8 "$CH/reads_headconst.out"
