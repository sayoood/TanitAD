#!/usr/bin/env bash
# r10bev_devbox_pinned.sh -- R10-BEV (arm nt-r10bev-s0, profile r10bev) DEV-BOX half of the launch gate at C = 295195b6510c649195a9be838e989695e440c674.
# Adapted from E:/Projects/TanitAD-artifacts/mm/a1x_devbox_pinned.sh. Differences: profile/arm/argv; the argv given to --argv-file is the Thor-FILLED copy
# (evidence is bound to ctx.argv_sha256, launch_gate.py:2722 + evidence_rejections in finalize :12814-12840, so the dev-box run must hash the same argv the
# gate/fire will); waits for commit memory >= 10 GB (REFe may be training); on PASS ships the evidence to Thor with an md5 check (LC_ALL=C sort both sides).
# usage: bash r10bev_devbox_pinned.sh <C 40-hex> <filled argv json>
set -u
C="${1:?commit}"; ARGV="${2:?filled argv}"; c12="${C:0:12}"
MIR=C:/Users/Admin/tanitad-push
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
ARM=nt-r10bev-s0
T="F:/ntgate/ntlt_$c12"
OUT="F:/ntgate/ntev/devbox_evidence_${c12}_$ARM"
TMPD="C:/Users/Admin/ntgate_tmp_r10bev_$c12"
HOST=tanitad-thor-wifi
DEST=/home/nvidia/r8ns/nt/devbox_evidence_${c12}_$ARM
[ "$(git -C $MIR rev-parse "$C^{commit}")" = "$C" ] || { echo "ZZR10DEV-REFUSED commit $C not in the mirror"; exit 3; }
[ ! -e "$OUT" ] || { echo "ZZR10DEV-REFUSED $OUT exists"; exit 3; }
[ -s "$ARGV" ] || { echo "ZZR10DEV-REFUSED no argv $ARGV"; exit 3; }
if [ ! -d "$T/stack" ]; then
  mkdir -p "$T" && git -C $MIR -c core.autocrlf=false archive "$C" stack taniteval | tar --force-local -x -C "$T" || { echo "ZZR10DEV-REFUSED tree export"; exit 3; }
fi
n=$(find "$T" -type f | wc -l); want=$(git -C $MIR ls-tree -r --name-only "$C" -- stack taniteval | wc -l)
[ "$n" = "$want" ] || { echo "ZZR10DEV-REFUSED tree has $n files, commit has $want"; exit 3; }
# commit memory gate: >= 10 GB FreeVirtualMemory (another session may be training); poll in-script, no model turns
for i in $(seq 1 720); do
  fv=$(powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)" | tr -dc 0-9)
  [ "${fv:-0}" -ge 10 ] && break
  [ $((i % 10)) = 1 ] && echo "ZZR10DEV-WAIT-MEM $(date -u +%FT%TZ) free virtual ${fv} GB < 10"
  sleep 60
done
[ "${fv:-0}" -ge 10 ] || { echo "ZZR10DEV-REFUSED commit memory ${fv} GB after 12 h"; exit 4; }
mkdir -p "$TMPD"
export TMP="$(cygpath -w "$TMPD")" TEMP="$(cygpath -w "$TMPD")"
unset MSYS_NO_PATHCONV
export CUDA_VISIBLE_DEVICES=-1
export TANITAD_LIDAR_BEV_GT_DIR="E:/Projects/TanitAD-artifacts/bev-lidar-gt-b1eval-20260913"
export TANITAD_CALIB_DIR="E:/Projects/TanitAD-artifacts/hf-corpus-aug-20260915/stage/calibration"
echo "ZZR10DEV-START $(date -u +%FT%TZ) commit $C tree $T ($n files) out $OUT tmp $TMP free virtual ${fv} GB"
"$PY" "$T/stack/scripts/launch_gate.py" run --profile r10bev --stage devbox --tree "$T" --commit "$C" \
  --argv-file "$ARGV" --out-dir "$OUT" --git-dir "$MIR/.git" --suite-work F:/ntgate/gsw --cpu-only
rc=$?
echo "ZZR10DEV-END $(date -u +%FT%TZ) rc=$rc"
ls "$OUT" "$OUT/evidence" 2>&1 | head -20
E="$OUT/evidence/G-SUITE-PINNED.json"
[ -s "$E" ] || { echo "ZZR10DEV-NOEVIDENCE"; exit 5; }
st=$("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['status']); print(d['reasons'][:5], file=sys.stderr)" "$E")
echo "G-SUITE-PINNED $st"
[ "$st" = PASS ] || { echo "ZZR10DEV-FAIL not shipping"; exit 6; }
# ---- ship (PASS only): scp to .tmp, md5 every file (C-sorted), rename ----
ssh -n -o BatchMode=yes "$HOST" "test -e $DEST -o -e $DEST.tmp" && { echo "ZZR10DEV-SHIP-REFUSED $DEST exists on Thor"; exit 7; }
tar --force-local -c -C "$OUT" . | ssh -o BatchMode=yes "$HOST" "mkdir $DEST.tmp && tar -x -C $DEST.tmp" || { echo "ZZR10DEV-SHIP-SCPFAIL"; exit 7; }
# MM 2026-12-06: git-bash md5sum marks binary mode with "*" ("<md5> *./f"); Thor prints "<md5>  ./f". Normalise or every line differs.
( cd "$OUT" && find . -type f -exec md5sum {} + | sed "s/ \*\./  ./" | LC_ALL=C sort -k2 ) > "$TMPD/local.md5"
ssh -n -o BatchMode=yes "$HOST" "cd $DEST.tmp && find . -type f -exec md5sum {} + | LC_ALL=C sort -k2" | tr -d '\r' > "$TMPD/thor.md5"
if cmp -s "$TMPD/local.md5" "$TMPD/thor.md5"; then
  ssh -n -o BatchMode=yes "$HOST" "mv $DEST.tmp $DEST" && echo "ZZR10DEV-SHIP-OK $(wc -l < "$TMPD/local.md5") files md5-verified -> $DEST"
else
  echo "ZZR10DEV-SHIP-MISMATCH (left at $DEST.tmp)"; diff "$TMPD/local.md5" "$TMPD/thor.md5" | head; exit 8
fi
