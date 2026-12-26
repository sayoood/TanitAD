#!/usr/bin/env bash
# MM 2026-12-07: verify FDISK fix 2 on the PR-S tree: (1) the whole FL file GREEN; (2) mutation: drop the test's R9FL_DF env line ->
# the new RED arm must FAIL (and only it); the file is restored byte-identically (sha256 checked).
R=C:/Users/Admin/prs_land
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
W=$(cygpath -w "$R/tree")
export CUDA_VISIBLE_DEVICES=-1
export PYTHONPATH="$W\\stack;$W\\stack\\scripts;$W"
T=tests/test_r9e3_kit_k2dc02_fl.py
cd "$R/tree/stack" || exit 2
mkdir -p "$R/bt/v"
s0=$(sha256sum < "$T" | cut -c1-64)
"$PY" -m pytest "$T" -q -p no:cacheprovider --basetemp "$R/bt/v/green" > "$R/verify_fl_green.log" 2>&1
echo "GREEN rc=$? $(grep -a -E '(passed|failed)' "$R/verify_fl_green.log" | tail -1)"
rm -rf "${R:?}/bt/v/green"
cp -p "$T" "$R/fl_test_backup.py"
grep -v 'e\["R9FL_DF"\] = ' "$R/fl_test_backup.py" > "$T"
echo "mutant drops $(( $(wc -l < "$R/fl_test_backup.py") - $(wc -l < "$T") )) line(s)"
"$PY" -m pytest "$T" -q -p no:cacheprovider --basetemp "$R/bt/v/mut" > "$R/verify_fl_mutant.log" 2>&1
echo "MUTANT rc=$? $(grep -a -E '(passed|failed)' "$R/verify_fl_mutant.log" | tail -1)"
grep -a -E '^FAILED' "$R/verify_fl_mutant.log"
rm -rf "${R:?}/bt/v/mut"
cp -p "$R/fl_test_backup.py" "$T"
s1=$(sha256sum < "$T" | cut -c1-64)
[ "$s0" = "$s1" ] && echo "RESTORED sha256 equal $s0" || echo "RESTORE MISMATCH $s0 $s1"
cmp -s "$T" "$R/stage/stack/$T" && echo "tree copy == staged copy" || echo "TREE != STAGE"
echo ZZVERIFYFL-DONE
