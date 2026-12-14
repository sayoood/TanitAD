#!/usr/bin/env bash
# pull_a189.sh -- DEV BOX. After A189_REENCODE.DONE: pull the 141 token files of D:\tanitad\a189\out\eval_E1_s0 to C:/Users/Admin/v8proof_a189/tokens_E1_s0 with sftp, check EVERY file's sha256 against
# (1) the hash computed ON box 2 (one Get-FileHash pass) and (2) the sha256 the re-encode recorded in A189_E1_TOKENS.json; verify_pull_a189.py then checks shape, dtype and the distance to the E0 cache (about 0.39 relative L2, ADD176 measured 0.3917).
# ONLY when all of it passed the box-2 output folder is deleted (literal path, logged in C:/Users/Admin/v8proof_a189/DELETIONS_A189.log). Nothing is deleted on a failed check. Free space on C: must be at least 3 GB.
# The box-2 job file and the LoRA/frames/caches are NOT touched (they are ADD175/176 inputs). NOT run by the builder.
set -u
OUT=${A189_PULL:-/c/Users/Admin/v8proof_a189}; D=$OUT/tokens_E1_s0; RB='D:/tanitad/a189/out/eval_E1_s0'; RBW='D:\tanitad\a189\out\eval_E1_s0'
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; KIT=${A189_CODE:-/f/TanitAD-scratch/v8proof/a189/code}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
ts() { date '+%Y-%m-%d %H:%M:%S'; }
mkdir -p "$OUT"
free=$(df -k /c | tail -n1 | awk '{print $4}'); [ "${free:-0}" -ge 3000000 ] || { echo "C: free below 3 GB"; exit 4; }
s=$($SSH 'if exist D:\tanitad\a189\A189_REENCODE.DONE (echo DONE) else (echo WAIT)' 2>/dev/null | tr -d '\r' | tail -n1)
[ "$s" = DONE ] || { echo "A189_REENCODE.DONE absent on box 2 (state '$s')"; exit 2; }
# hashes computed on box 2, one line per file: <sha256> <name>
$SSH "powershell -NoProfile -Command \"Get-ChildItem '$RBW' -File | ForEach-Object { (Get-FileHash -Algorithm SHA256 -LiteralPath \$_.FullName).Hash.ToLower() + ' ' + \$_.Name }\"" 2>/dev/null | tr -d '\r' | grep -E '^[0-9a-f]{64} ' > "$OUT/BOX2_SHA.txt"
n=$(grep -c '\.pt$' "$OUT/BOX2_SHA.txt"); [ "$n" = 141 ] || { echo "box 2 holds $n token files, expected 141"; exit 1; }
rm -rf "$D.part"  # the folder itself is fetched: this server expands no remote wildcard (first pull 2026-12-14 copied 0 files)
printf 'get -r "/%s" "%s"\n' "$RB" "$(cygpath -m "$D.part")" > "$OUT/.pull.sftp"
timeout 3000 sftp -b "$OUT/.pull.sftp" -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 < /dev/null
bad=0; while read -r h f; do g=$(sha256sum "$D.part/$f" 2>/dev/null | cut -c1-64); [ "$g" = "$h" ] || { echo "MISMATCH $f"; bad=1; }; done < "$OUT/BOX2_SHA.txt"
[ "$bad" = 0 ] || { echo "sha mismatch: nothing deleted"; exit 1; }
"$PY" -I "$KIT/verify_pull_a189.py" "$(cygpath -m "$D.part")" || { echo "verify failed: nothing deleted"; exit 1; }
rm -rf "$D"; mv "$D.part" "$D"; rm -f "$OUT/.pull.sftp"
sz=$($SSH "powershell -NoProfile -Command \"(Get-ChildItem '$RBW' -Recurse -File | Measure-Object Length -Sum).Sum\"" 2>/dev/null | tr -d '\r' | tail -n1)
# delete the box-2 output by literal path (own output of this job, banked here and verified)
$SSH "powershell -NoProfile -Command \"Remove-Item -LiteralPath 'D:\\tanitad\\a189\\out\\eval_E1_s0' -Recurse -Force\"" > /dev/null 2>&1
gone=$($SSH 'if exist D:\tanitad\a189\out\eval_E1_s0 (echo present) else (echo gone)' 2>/dev/null | tr -d '\r' | tail -n1)
echo "$(ts) DELETED-ON-BOX2 D:/tanitad/a189/out/eval_E1_s0 ${sz} bytes state=${gone}" >> "$OUT/DELETIONS_A189.log"
echo "PULL_A189_DONE $n files; box-2 output $gone"
