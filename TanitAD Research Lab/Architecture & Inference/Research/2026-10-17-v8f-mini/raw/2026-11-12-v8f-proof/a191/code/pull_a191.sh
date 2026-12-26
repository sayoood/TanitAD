#!/usr/bin/env bash
# pull_a191.sh -- DEV BOX. After A191.DONE: pull the small result files of D:\tanitad\a191\<root>\out (RESULT_A191.json, DETECT_A191.json, CONTROL1_A191.json, SELFTEST_A191.json) to
# C:/Users/Admin/v8proof_a191/<root>, one sftp per file (a batch stops at the first missing file), sha256 of every file against Get-FileHash on box 2. Nothing is deleted on box 2 (the feature dumps, about
# 100 MB, stay for a re-read). NOT run by the builder for the real root.
set -u
ROOTN=${A191_ROOT:-run}; OUT=${A191_PULL:-/c/Users/Admin/v8proof_a191}/$ROOTN; mkdir -p "$OUT"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
RB="D:/tanitad/a191/$ROOTN"; RBW="D:\\tanitad\\a191\\$ROOTN"
s=$($SSH "if exist $RBW\\A191.DONE (echo DONE) else (echo WAIT)" 2>/dev/null | tr -d '\r' | tail -n1)
[ "$s" = DONE ] || { echo "A191.DONE absent on box 2 (state '$s')"; exit 2; }
FILES="out/RESULT_A191.json out/DETECT_A191.json out/CONTROL1_A191.json out/SELFTEST_A191.json"
bad=0
for f in $FILES; do
  b=$(basename "$f")
  printf 'get "/%s/%s" "%s/%s"\n' "$RB" "$f" "$(cygpath -m "$OUT")" "$b" > "$OUT/.pull.sftp"
  sftp -b "$(cygpath -m "$OUT/.pull.sftp")" -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 < /dev/null
  [ -f "$OUT/$b" ] || { echo "MISSING $b (not every phase makes every file)"; continue; }
  h=$($SSH "powershell -NoProfile -Command \"(Get-FileHash -Algorithm SHA256 -LiteralPath '$RBW\\$(echo "$f" | tr / '\\')').Hash.ToLower()\"" 2>/dev/null | tr -d '\r' | tail -n1)
  g=$(sha256sum "$OUT/$b" | cut -c1-64); [ "$g" = "$h" ] || { echo "MISMATCH $b"; bad=1; }
done
rm -f "$OUT/.pull.sftp"
[ "$bad" = 0 ] || { echo "sha mismatch"; exit 1; }
echo "PULL_A191_DONE into $OUT"
