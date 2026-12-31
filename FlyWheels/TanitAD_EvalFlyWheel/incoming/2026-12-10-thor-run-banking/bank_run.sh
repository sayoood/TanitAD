#!/bin/bash
# bank_run.sh <thor run dir> <repo> <prefix in repo> -- MM 2026-12-10. Banks EVERY file of a Thor run dir to a PRIVATE HF repo, one file at a time
# through C:/Users/Admin/hfbank/stage (max one file on C:). Per file: Thor sha256 -> scp -> local sha256 == Thor -> upload -> HF's LFS sha256
# (or git blob id for a non-LFS file) == local -> manifest row VERIFIED -> local copy deleted. NEVER deletes anything on Thor.
# Output: manifest.tsv rows "<path>\t<bytes>\t<thor sha256>\t<hf sha256|blob>\t<VERIFIED|MISMATCH>"; markers ZZBANK-DONE / ZZBANK-FAIL.
set -u
SRC=${1:?thor dir}; REPO=${2:?repo}; PFX=${3:?prefix}
H=C:/Users/Admin/hfbank; ST=$H/stage; PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
M=$H/manifest_$(basename "$SRC").tsv
mkdir -p "$ST"
export HF_TOKEN=$(grep -oE 'hf_[A-Za-z0-9]+' E:/Projects/TanitAD/Keys.txt | head -n 1)
[ -n "$HF_TOKEN" ] || { echo "ZZBANK-FAIL no token"; exit 9; }
"$PY" -I $H/hfbank.py ensure "$REPO" || { echo "ZZBANK-FAIL ensure"; exit 9; }
LIST=$(ssh -n -o BatchMode=yes -o ConnectTimeout=20 tanitad-thor-wifi "cd '$SRC' && find . -type f -printf '%s %P\n' | sort -n")
[ -n "$LIST" ] || { echo "ZZBANK-FAIL empty list"; exit 9; }
bad=0
while read -r sz rel; do
  [ -n "$rel" ] || continue
  if grep -qP "^\Q$PFX/$rel\E\t.*\tVERIFIED$" "$M" 2>/dev/null; then echo "skip (verified) $rel"; continue; fi
  ts=$(ssh -n -o BatchMode=yes -o ConnectTimeout=20 tanitad-thor-wifi "nice -n 19 ionice -c3 sha256sum '$SRC/$rel'" | cut -c1-64)
  loc="$ST/$(echo "$rel" | tr '/' '_')"
  scp -q -o BatchMode=yes "tanitad-thor-wifi:$SRC/$rel" "$loc" || { echo "ZZBANK-FAIL scp $rel"; exit 9; }
  ls_=$(sha256sum "$loc" | cut -c1-64)
  [ "$ls_" = "$ts" ] || { echo "ZZBANK-FAIL local sha != thor for $rel"; rm -f -- "$loc"; exit 9; }
  ok=0
  for t in 1 2 3; do "$PY" -I $H/hfbank.py up "$REPO" "$loc" "$PFX/$rel" && { ok=1; break; }; echo "upload try $t failed: $rel"; sleep 60; done
  [ $ok = 1 ] || { echo "ZZBANK-FAIL upload $rel"; rm -f -- "$loc"; exit 9; }
  inf=$("$PY" -I $H/hfbank.py info "$REPO" "$PFX/$rel")
  hs=$(printf '%s' "$inf" | cut -f3); hb=$(printf '%s' "$inf" | cut -f4)
  if [ "$hs" = NOLFS ]; then want=$(git hash-object --no-filters "$loc"); got=$hb; else want=$ts; got=$hs; fi
  if [ "$got" = "$want" ]; then v=VERIFIED; else v=MISMATCH; bad=$((bad+1)); fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$PFX/$rel" "$sz" "$ts" "$got" "$v" >> "$M"
  echo "$v $rel"
  rm -f -- "$loc"
done <<< "$LIST"
n=$(grep -c . "$M"); nv=$(grep -c $'\tVERIFIED$' "$M")
if [ $bad = 0 ]; then echo "ZZBANK-DONE repo=$REPO files=$n verified=$nv"; else echo "ZZBANK-FAIL mismatches=$bad"; fi
