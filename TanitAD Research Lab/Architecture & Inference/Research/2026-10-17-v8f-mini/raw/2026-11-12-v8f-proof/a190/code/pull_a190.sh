#!/usr/bin/env bash
# pull_a190.sh -- DEV BOX. After A190.DONE: pull the small result files of D:\tanitad\a190\<root>\out (RESULT_A190.json, POWER_CTLR_A190.json, CONTROL1, E0_ROUTE, TIME_CHECK, P_LIST.txt) and the token
# manifest A190_E1_TOKENS.json to C:/Users/Admin/v8proof_a190/<root>, sha256 of every file against Get-FileHash on box 2. Only when all match, the box-2 token folder (about 0.8 GB, re-creatable
# from the LoRA and the frames in about 10 GPU-min) is deleted by literal path and logged in DELETIONS_A190.log. States (about 40 MB) stay on box 2 for a re-read. NOT run by the builder.
set -u
ROOTN=${A190_ROOT:-run}; OUT=${A190_PULL:-/c/Users/Admin/v8proof_a190}/$ROOTN; mkdir -p "$OUT"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
RB="D:/tanitad/a190/$ROOTN"; RBW="D:\\tanitad\\a190\\$ROOTN"
s=$($SSH "if exist $RBW\\A190.DONE (echo DONE) else (echo WAIT)" 2>/dev/null | tr -d '\r' | tail -n1)
[ "$s" = DONE ] || { echo "A190.DONE absent on box 2 (state '$s')"; exit 2; }
FILES="out/RESULT_A190.json out/POWER_CTLR_A190.json out/E0_ROUTE_A190.json out/TIME_CHECK_A190.json out/P_LIST.txt tokens_E1_s0/A190_E1_TOKENS.json"
: > "$OUT/.pull.sftp"; bad=0
for f in $FILES; do
  printf 'get "/%s/%s" "%s/%s"\n' "$RB" "$f" "$(cygpath -m "$OUT")" "$(basename "$f")" >> "$OUT/.pull.sftp"
done
sftp -b "$OUT/.pull.sftp" -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 < /dev/null
for f in $FILES; do
  b=$(basename "$f"); [ -f "$OUT/$b" ] || { echo "MISSING $b (not every phase makes every file)"; continue; }
  h=$($SSH "powershell -NoProfile -Command \"(Get-FileHash -Algorithm SHA256 -LiteralPath '$RBW\\$(echo "$f" | tr / '\\')').Hash.ToLower()\"" 2>/dev/null | tr -d '\r' | tail -n1)
  g=$(sha256sum "$OUT/$b" | cut -c1-64); [ "$g" = "$h" ] || { echo "MISMATCH $b"; bad=1; }
done
[ "$bad" = 0 ] || { echo "sha mismatch: nothing deleted"; exit 1; }
if [ -f "$OUT/A190_E1_TOKENS.json" ]; then
  sz=$($SSH "powershell -NoProfile -Command \"(Get-ChildItem '$RBW\\tokens_E1_s0' -Recurse -File | Measure-Object Length -Sum).Sum\"" 2>/dev/null | tr -d '\r' | tail -n1)
  $SSH "powershell -NoProfile -Command \"Remove-Item -LiteralPath 'D:\\tanitad\\a190\\$ROOTN\\tokens_E1_s0' -Recurse -Force\"" > /dev/null 2>&1
  gone=$($SSH "if exist $RBW\\tokens_E1_s0 (echo present) else (echo gone)" 2>/dev/null | tr -d '\r' | tail -n1)
  echo "$(date '+%Y-%m-%d %H:%M:%S') DELETED-ON-BOX2 D:/tanitad/a190/$ROOTN/tokens_E1_s0 ${sz} bytes state=${gone}" >> "$OUT/DELETIONS_A190.log"
fi
rm -f "$OUT/.pull.sftp"; echo "PULL_A190_DONE into $OUT"
