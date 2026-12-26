#!/bin/bash
# rebuild.sh OUT_DIR : the whole kit14 generation, in order: mk_kit14.py (counted renames + hand files), patch_checker_bsm.py (the checker), edit_kit14_a.py, edit_kit14_b.py ...
set -e
OUT="${1:?OUT_DIR}"
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
B=F:/TanitAD-scratch/rollhist/deepbank/kit14/build
$PY -I -X utf8 $B/mk_kit14.py "$OUT" > "$B/../tmp/rebuild_$(basename $OUT).mk.log"
$PY -I -X utf8 "$OUT/patch_checker_bsm.py" > "$B/../tmp/rebuild_$(basename $OUT).patch.log"
for e in $B/edit_kit14_*.py; do $PY -I -X utf8 "$e" "$OUT" ; done
echo REBUILD-OK
