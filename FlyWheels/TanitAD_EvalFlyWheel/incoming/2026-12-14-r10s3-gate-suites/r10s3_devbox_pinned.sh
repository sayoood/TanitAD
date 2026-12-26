#!/usr/bin/env bash
# r10s3_devbox_pinned.sh -- DEV-BOX half (G-SUITE-PINNED) of the launch gate for ONE S3 arm. MM 4a3d05, 2026-12-14.
# usage: bash r10s3_devbox_pinned.sh <C 40-hex> <arm nt-r10s3h-s0 | nt-r10s3f-s0> <Thor-FILLED argv json of that arm and commit>
# Evidence is bound to (profile, commit, tree, argv sha256): each arm needs its own run, and the argv must be the Thor-filled copy.
# From r10bev_devbox_pinned_rl.sh (PASS at 3201be5c). Re-derived for S3: arm -> profile, argv checks (no open fill, names THIS arm), memory floor,
# disk checks. CPU ONLY: the one CUDA test is a registered skip ("no CUDA device"). ~55 min, ~5.5 GB commit memory, ~14.5 GB on F:, ~2 GB on C:.
# Memory (MM 2026-12-15, MEASURED per file at 9984d6b3, OPENBLAS_NUM_THREADS=1: launch_gate's own two processes ~1.0 GB, 50 of 55 files <= 2.3 GB, four > 2.5 GB):
# START floor 8 GB free commit (~5.5 GB peak + the 2 GB guard), and a GUARD for the whole run: capped2.py (beside this script) kills ONLY this run's process tree if free commit
# falls below R10S3DEV_GUARD_GB (default 2; agreement with the REFe session 2026-12-15), so the PI's programs are never starved. A guard kill = ZZR10S3DEV-GUARD-KILLED, nothing shipped.
set -u
say() { echo "$*"; }; refuse() { echo "ZZR10S3DEV-REFUSED $*"; exit 3; }
C="${1:?commit}"; ARM="${2:?arm}"; ARGV="${3:?filled argv}"; c12="${C:0:12}"
case "$ARM" in nt-r10s3h-s0) PROFILE=r10s3-h;; nt-r10s3f-s0) PROFILE=r10s3-f;; *) refuse "arm $ARM has no S3 profile here";; esac
MIR="${R10S3DEV_MIR:-C:/Users/Admin/tanitad-push}"; PY="${R10S3DEV_PY:-C:/Users/Admin/venvs/tanitad/Scripts/python.exe}"
NTG="${R10S3DEV_NTG:-F:/ntgate}"; TMPR="${R10S3DEV_TMP:-C:/Users/Admin}"; HOST="${R10S3DEV_HOST:-tanitad-thor-wifi}"; NT="${R10S3DEV_THOR_NT:-/home/nvidia/r8ns/nt}"
MINV="${R10S3DEV_MIN_COMMIT_GB:-8}"; GUARD="${R10S3DEV_GUARD_GB:-2}"; KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; MINF="${R10S3DEV_MIN_F_GB:-22}"; MINC="${R10S3DEV_MIN_C_GB:-10}"; POLL="${R10S3DEV_POLL_S:-60}"; MAXP="${R10S3DEV_MAX_POLLS:-720}"
T="$NTG/ntlt_$c12"; SW="$NTG/gsw"; OUT="$NTG/ntev/devbox_evidence_${c12}_$ARM"; TMPD="$TMPR/ntgate_tmp_r10s3_${c12}_$ARM"; DEST="$NT/devbox_evidence_${c12}_$ARM"
[ "${#C}" = 40 ] && [ "$(git -C "$MIR" rev-parse -q --verify "$C^{commit}")" = "$C" ] || refuse "commit $C not in the mirror (give all 40 characters)"
[ ! -e "$OUT" ] || refuse "$OUT exists"
[ -s "$ARGV" ] || refuse "no argv $ARGV"
# the kit's own rule (r10s3_prelaunch.sh FILLPY): only the "argv" list counts; the file's comment names the markers in every copy, filled or not
chk="$("$PY" -I -c 'import json, sys
t = json.load(open(sys.argv[1], encoding="utf-8"))["argv"]; left = [x for x in t if "@@FILL" in x or x.startswith("PENDING")]; runs = [x for x in t if "/runs/" in x and x.rstrip("/").endswith("/" + sys.argv[2])]
print("OPEN " + " ".join(left)[:200] if left else "ARGV-OK" if runs else "OTHER-ARM")' "$ARGV" "$ARM" 2>&1 | tail -n 1 | tr -d '\r')"
case "$chk" in ARGV-OK) ;; OPEN*) refuse "the argv still has an open fill: ${chk#OPEN }";; OTHER-ARM) refuse "the argv does not write to runs/$ARM: it is not this arm's argv";; *) refuse "cannot read the argv: $chk";; esac
mkdir -p "$SW"; left="$(ls -A "$SW")"; [ -z "$left" ] || refuse "$SW is not empty ($(echo $left | cut -c1-80)): an earlier run left it or is using it"
gb() { df -Pk "$1" | awk 'NR==2 { print int($4 / 1048576) }'; }
[ "$(gb "$NTG")" -ge "$MINF" ] || refuse "only $(gb "$NTG") GB free under $NTG (< $MINF)"
[ "$(gb "$TMPR")" -ge "$MINC" ] || refuse "only $(gb "$TMPR") GB free under $TMPR (< $MINC)"
if [ ! -d "$T/stack" ]; then mkdir -p "$T" && git -C "$MIR" -c core.autocrlf=false archive "$C" stack taniteval | tar --force-local -x -C "$T" || refuse "tree export"; fi
n=$(find "$T" -type f | wc -l); want=$(git -C "$MIR" ls-tree -r --name-only "$C" -- stack taniteval | wc -l)
[ "$n" = "$want" ] || refuse "the tree has $n files, the commit has $want"
freev() { if [ -n "${R10S3DEV_FAKE_COMMIT_GB:-}" ]; then echo "$R10S3DEV_FAKE_COMMIT_GB"; else powershell -NoProfile -Command "[int][math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)" | tr -dc 0-9; fi; }
fv=0; for i in $(seq 1 "$MAXP"); do fv=$(freev); [ "${fv:-0}" -ge "$MINV" ] && break; [ $((i % 10)) = 1 ] && say "ZZR10S3DEV-WAIT-MEM $(date -u +%FT%TZ) commit free ${fv} GB < $MINV"; sleep "$POLL"; done
[ "${fv:-0}" -ge "$MINV" ] || { echo "ZZR10S3DEV-REFUSED commit memory ${fv} GB < $MINV after $MAXP polls"; exit 4; }
mkdir -p "$TMPD"; export TMP="$(cygpath -w "$TMPD")" TEMP="$(cygpath -w "$TMPD")"; unset MSYS_NO_PATHCONV; export CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1
export TANITAD_LIDAR_BEV_GT_DIR="E:/Projects/TanitAD-artifacts/bev-lidar-gt-b1eval-20260913" TANITAD_CALIB_DIR="E:/Projects/TanitAD-artifacts/hf-corpus-aug-20260915/stage/calibration"
say "ZZR10S3DEV-START $(date -u +%FT%TZ) $ARM profile $PROFILE commit $C argv-file sha256 $(sha256sum < "$ARGV" | cut -c1-16) files $n commit free ${fv} GB"
"$PY" -I "$KIT/capped2.py" "$GUARD" "$TMPD.guard.json" "$PY" "$T/stack/scripts/launch_gate.py" run --profile "$PROFILE" --stage devbox --tree "$T" --commit "$C" --argv-file "$ARGV" --out-dir "$OUT" --git-dir "$MIR/.git" --suite-work "$SW" --cpu-only
grc=$?; say "ZZR10S3DEV-END $(date -u +%FT%TZ) rc=$grc"
[ "$grc" != 99 ] || { echo "ZZR10S3DEV-GUARD-KILLED free commit fell below $GUARD GB during the run; nothing shipped (peaks: $TMPD.guard.json; kept: $SW, $OUT; remove both by their literal paths before a re-run)"; exit 9; }
E="$OUT/evidence/G-SUITE-PINNED.json"; [ -s "$E" ] || { echo "ZZR10S3DEV-NOEVIDENCE (kept: $SW, $TMPD)"; exit 5; }
st=$("$PY" -I -c 'import json, sys; d = json.load(open(sys.argv[1], encoding="utf-8")); b = d.get("binding") or {}; print(d.get("status") if (b.get("profile"), b.get("commit")) == (sys.argv[2], sys.argv[3]) else "WRONG-BINDING"); print(ascii((d.get("reasons") or [])[:5]), file=sys.stderr)' "$E" "$PROFILE" "$C" | tr -d '\r')
say "G-SUITE-PINNED $st"; [ "$st" = PASS ] || { echo "ZZR10S3DEV-FAIL $st: not shipped (kept for diagnosis: $SW, $TMPD)"; exit 6; }
ssh -n -o BatchMode=yes "$HOST" "test -e $DEST -o -e $DEST.tmp" && { echo "ZZR10S3DEV-SHIP-REFUSED $DEST exists on Thor"; exit 7; }
tar --force-local -c -C "$OUT" . | ssh -o BatchMode=yes "$HOST" "mkdir $DEST.tmp && tar -x -C $DEST.tmp" || { echo "ZZR10S3DEV-SHIP-FAIL"; exit 7; }
( cd "$OUT" && find . -type f -exec md5sum {} + | sed "s/ \*\./  ./" | LC_ALL=C sort -k2 ) > "$TMPD.local.md5"
ssh -n -o BatchMode=yes "$HOST" "cd $DEST.tmp && find . -type f -exec md5sum {} + | sed 's/ \*\./  ./' | LC_ALL=C sort -k2" | tr -d '\r' > "$TMPD.thor.md5"
[ -s "$TMPD.local.md5" ] && cmp -s "$TMPD.local.md5" "$TMPD.thor.md5" || { echo "ZZR10S3DEV-SHIP-MISMATCH (left at $DEST.tmp)"; diff "$TMPD.local.md5" "$TMPD.thor.md5" | head; exit 8; }
ssh -n -o BatchMode=yes "$HOST" "mv $DEST.tmp $DEST" || { echo "ZZR10S3DEV-SHIP-FAIL rename"; exit 7; }
# own, re-creatable (a git export and pytest temp), only after the evidence is on Thor; the other arm re-uses $T
rm -rf "${SW:?}/f${C:0:10}" "${TMPD:?}" "${TMPD:?}.local.md5" "${TMPD:?}.thor.md5" "${TMPD:?}.guard.json"; [ -e "$SW/f${C:0:10}" ] && say "NOT deleted: $SW/f${C:0:10}"
echo "ZZR10S3DEV-SHIP-OK $ARM -> $DEST"
