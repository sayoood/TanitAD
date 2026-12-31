#!/usr/bin/env bash
# MM 2026-11-29: pre-land test of the VAGT launch_gate registration (card section 13 item 6: re-run the launch_gate tests, a pin edit moves fingerprints).
# Exports tip TIPC twice (BASE = unchanged, PAT = patch applied + VAGT build files in refe/), runs every refe test file that names launch_gate / LG.
# on PAT; each file that fails is re-run on BASE, so a PAT-only failure (a regression) is separated from a tree-env failure. CPU only. Detached.
set -u
TIPC=9e844512c6ec98554d54aa432dde5633d4601b50
M=/c/Users/Admin/tanitad-push
V=/e/Projects/TanitAD-artifacts/vagt
W=/e/Projects/TanitAD-artifacts/mm/land/vagtlg
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
ST=$W/STATE.txt
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
export TMP='E:\Projects\TanitAD-artifacts\vagt\tmp\frz_pytmp' TEMP='E:\Projects\TanitAD-artifacts\vagt\tmp\frz_pytmp'
mkdir -p "$V/tmp/frz_pytmp" "$W/logs_pat" "$W/logs_base"
: > $ST
for t in base pat; do
  X=$V/tmp/frz_$t
  if [ ! -f "$X/.export_ok" ]; then
    mkdir -p "$X"
    git -C $M -c core.autocrlf=false archive $TIPC "$PKR/refe" "$PKR/splits" "$PKR/code" "$PKR/eval" stack taniteval tools | tar -x -C "$X" || { echo "EXPORT_FAIL $t" >> $ST; exit 2; }
    touch "$X/.export_ok"
  fi
done
P=$V/tmp/frz_pat/$PKR
if [ ! -f "$P/refe/.patched" ]; then
  (cd "$P" && patch -p1 --no-backup-if-mismatch < $V/build/patches/launch_gate_vagt.diff) >> $ST 2>&1 || { echo "PATCH_FAIL" >> $ST; exit 3; }
  for f in agent_head.py vagt_gate.py vagt_train.py vagt_labels.py vagt_paths.py vagt_checker.py vagt_checker_control.py make_smoke_fixture.py; do cp $V/build/$f "$P/refe/$f"; done
  mkdir -p "$P/refe/tests"
  for f in test_agent_head.py test_vagt_gate.py test_vagt_checker_geo.py test_vagt_checker_mft.py; do cp $V/build/tests/$f "$P/refe/tests/$f"; done
  touch "$P/refe/.patched"
fi
echo "check_b(defaults): $(cd "$P/refe" && $PY $V/chain/check_b.py 2>&1 | tail -2 | tr '\n' ' ')" >> $ST
echo "check_b(env): $(cd "$P/refe" && TANITAD_REFE_PKG="$P/refe" TANITAD_STACK="$V/tmp/frz_pat/stack" $PY $V/chain/check_b.py 2>&1 | tail -2 | tr '\n' ' ')" >> $ST
echo "check_c: $($PY $V/chain/check_c.py $V/build "$P/refe" 2>&1 | tail -2 | tr '\n' ' ')" >> $ST
FILES=$(cd "$P/refe" && grep -l -E "launch_gate|LG\." test_*.py | sort)
echo "files: $(echo $FILES | wc -w)" >> $ST
memgate() { local fm i; for i in $(seq 1 120); do fm=$(powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1024)" | tr -d '\r'); [ "${fm:-0}" -ge 3000 ] && return 0; sleep 20; done; return 0; }
diskgate() { local fe; fe=$(df -BG --output=avail /e | tail -1 | tr -dc '0-9'); [ "${fe:-0}" -ge 6 ] || { echo "STOP: E: free ${fe} GB < 6 GB" >> $ST; date -u +%FT%TZ > $W/FRZ_DONE; exit 4; }; }
run1() {  # $1 = base|pat, $2 = file.  refe tests are scripts (56 of 59 have a __main__ or module-level checks): run as `python <file>`, rc != 0 = FAIL
  local d=$V/tmp/frz_$1/$PKR/refe
  memgate; diskgate
  local t0=$(date +%s)
  (cd "$d" && timeout 1800 $PY "$2" > $W/logs_$1/$2.log 2>&1)
  local rc=$?
  echo "$1 $2 rc=$rc $(( $(date +%s) - t0 ))s $(tail -1 $W/logs_$1/$2.log | tr -d '\r' | cut -c1-120)" >> $ST
  return $rc
}
for f in $FILES; do
  run1 pat "$f" || run1 base "$f"
done
for f in test_agent_head.py; do (cd "$P/refe/tests" && $PY -m pytest -q -p no:cacheprovider $f > $W/logs_pat/vagt_$f.log 2>&1); echo "pat vagt tests/$f rc=$? $(tail -1 $W/logs_pat/vagt_$f.log | tr -d '\r')" >> $ST; done
date -u +%FT%TZ > $W/FRZ_DONE
