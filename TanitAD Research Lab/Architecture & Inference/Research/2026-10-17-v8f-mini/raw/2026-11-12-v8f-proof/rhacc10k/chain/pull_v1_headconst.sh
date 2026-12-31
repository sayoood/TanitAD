#!/usr/bin/env bash
# pull_v1_headconst.sh -- card ADD154 amendment 1: pull card ADD152's six V1 runs (read-only on box 2; nothing deleted there) into rulefc/hk/pull and
# rulefc/hk/pullp30, each verified file by file by sha256 against box 2. Writes <key>.box2sha.txt beside each run. Markers: ZZV1-DONE, ZZV1-STOP <why>.
set -u
HK=/f/TanitAD-scratch/v8proof/rulefc/hk
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
SB=/c/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/45c4355c-2638-43ea-b0d4-0de804f005e0/scratchpad/sb_v1.txt
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stop() { echo "ZZV1-STOP $1 $(ts)"; exit 2; }
b2hash() {
  $SSH "powershell -NoProfile -Command \"\$r='$1'; Get-ChildItem -LiteralPath \$r -Recurse -File | ForEach-Object { (Get-FileHash -Algorithm SHA256 -LiteralPath \$_.FullName).Hash.ToLower() + ' ' + \$_.FullName.Substring(\$r.Length + 1).Replace('\\','/') }\"" 2>/dev/null | tr -d '\r'
}
mkdir -p "$HK/pull" "$HK/pullp30"
for k in H_RQ50KV1_s0 H_RQ50KV1_s1 H_RQ50KV1_s2 H_RQ50KV1_P30_s0 H_RQ50KV1_P30_s1 H_RQ50KV1_P30_s2; do
  dst="$HK/pull"; [[ "$k" == *_P30_* ]] && dst="$HK/pullp30"
  [ -e "$dst/$k" ] && stop "exists $dst/$k"
  printf 'get -r /D:/tanitad/rhacc10k/runs/%s %s/%s\n' "$k" "$dst" "$k" > "$SB"
  sftp -b "$SB" -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 || stop "pull $k"
  b2hash "D:\\tanitad\\rhacc10k\\runs\\$k" > "$dst/$k.box2sha.txt"
  v=$("$PY" -I -B "$HK/verify_pull.py" "$dst/$k.box2sha.txt" "$dst/$k"); echo "$(ts) $k $v"
  [[ "$v" == VERIFY-OK* ]] || stop "verify $k"
done
echo "ZZV1-DONE $(ts)"
