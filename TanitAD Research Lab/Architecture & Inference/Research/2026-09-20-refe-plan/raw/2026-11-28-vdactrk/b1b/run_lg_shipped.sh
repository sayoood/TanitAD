#!/bin/bash
# MM 2026-11-29: test_launch_gate.py on a SHIPPED tree of the landed commit 147ac773 (VDAC-TRK B1/B1b/B2).
# (1) pristine export, (2) launch_gate.py ship-manifest exactly as ds_step2.sh does (must print ZZSHIP_OK),
# (3) only THEN the dev box's drive-letter map D:->E: in two test constants (gate_fixture.py:17, test_launch_gate.py:33),
#     because this box mounts the data drive as E:, (4) the full test_launch_gate.py, REFE_BACKBONE_ROOT on E:.
# Output: F:/vdactrk_meta/suite/s147/{ship.log,lg.log,lg.rc,DONE}
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
set -u
LANDED=147ac773ee4ddb155e2459494d724a8f21b6321b
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
S=F:/vdactrk_meta/suite/s147
TIP=$S/tip; PKG="$TIP/$PKR"; T=$S/tmp
mkdir -p "$TIP" "$T"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TEMP="$(cygpath -w $T)" TMP="$(cygpath -w $T)" TMPDIR="$T"
say() { echo "[$(date -u +%H:%M:%SZ)] $*" >> "$S/chain.log"; }
say "export $LANDED"
git -C C:/Users/Admin/tanitad-push -c core.autocrlf=false archive $LANDED "$PKR/refe" "$PKR/splits" "$PKR/code" "$PKR/eval" "$PKR/raw/2026-11-28-vdactrk" | tar -x -C "$TIP" || { say EXTRACT_FAIL; echo "rc EXTRACT_FAIL" > "$S/DONE"; exit 1; }
cd "$PKG/refe" || exit 1
"$PY" launch_gate.py ship-manifest --pkg "$PKG" --commit $LANDED --git-dir C:/Users/Admin/tanitad-push/.git --repo-prefix "$PKR/" --out "$PKG/SHIP_MANIFEST.json" > "$S/ship.log" 2>&1
say "ship-manifest rc $? : $(grep -o 'ZZSHIP_[A-Z]*.*' "$S/ship.log" | head -1 | cut -c1-200)"
grep -q ZZSHIP_OK "$S/ship.log" || { echo "rc SHIP_FAIL" > "$S/DONE"; exit 1; }
sed -i 's#Path("D:/Projects/TanitAD/data/refe_consistent")#Path("E:/Projects/TanitAD/data/refe_consistent")#' gate_fixture.py
sed -i 's#Path("D:/Projects/TanitAD/products/#Path("E:/Projects/TanitAD/products/#' test_launch_gate.py
say "drive-letter map applied AFTER the ship: $(grep -c 'E:/Projects/TanitAD' gate_fixture.py) + $(grep -c 'E:/Projects/TanitAD' test_launch_gate.py) lines"
REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones "$PY" test_launch_gate.py > "$S/lg.log" 2>&1 < /dev/null
rc=$?; echo "$rc" > "$S/lg.rc"
say "test_launch_gate.py rc $rc | $(grep -av '^\s*$' "$S/lg.log" | tail -n 1 | cut -c1-220)"
echo "rc $rc" > "$S/DONE"
