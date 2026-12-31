#!/bin/bash
# Rebuilds the scratch export of BASE, applies the combined closure, runs every test ONE AT A TIME behind the commit gate, prints a per-file verdict.
#   bash verify_all.sh <work dir (new, empty)> [base sha]       delete <work dir> afterwards (it is ~400 MB plus pytest temp)
# Each test is run AS A SCRIPT (the form the gate's G-SUITE uses: rc 0 + token on stdout); the Level 2 files run pytest from their __main__ (l2_suite_mains.patch).
set -u
W="$1"; BASE="${2:-d5b35dde72729648287f33ba07049ec866c8b30d}"
S=E:/Projects/TanitAD-artifacts; C=$S/level2/build/gate_stage/combined; B=$S/level2/build
PK="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
mkdir -p "$W" || exit 9
git -C C:/Users/Admin/tanitad-push archive "$BASE" "$PK/refe" "$PK/eval/p5c" | tar -x -C "$W" || exit 9
R="$W/$PK/refe"; cd "$R" || exit 9
patch -p1 < $S/vagt/forecast/build/gate_stage/vagt_gate_forecast.patch >/dev/null || exit 8
patch -p1 < $C/launch_gate_l2.diff >/dev/null || exit 8
patch -p1 < $C/test_profile_pins_f_l2.patch >/dev/null || exit 8
cp $B/gate_stage/l2_gate.py $B/l2_train.py $B/l2_common.py $B/l2_controls.py $B/l2_cv.py $B/l2_repro.py $B/build_index_l2.py $B/tests/test_l2_*.py $B/tests/synth.py $B/tests/tiny.py $S/vagt/forecast/build/gate_stage/test_vagt_gate_forecast.py .
patch --binary -p1 < $C/l2_suite_mains.patch >/dev/null || exit 8
echo "profiles: $(CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(cygpath -w "$R")" $PY -I -c "import launch_gate as L, l2_gate as G; print(len(L.PROFILES), sorted(G.profiles()))")"
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(cygpath -w "$R")"
for f in test_div_gate test_dose_gate test_field_p7_profile test_rep_gate test_s1zsm_gate test_safehead_ds test_scorer1p6_gate test_scorerft_profile test_vdac_gate test_launch_gate test_vagt_gate_forecast test_l2_data test_l2_gate test_l2_oof test_l2_train; do
  args=""; [ $f = test_launch_gate ] && args="--static --no-banked"
  [ $f = test_l2_oof ] && args="" && PYRUN="-m pytest -q -p no:cacheprovider" || PYRUN=""     # test_l2_oof is not a G-SUITE member: plain pytest
  out=$(C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I $S/mm/commitlog/cgate.py 7000 7200 -- $PY $PYRUN $f.py $args 2>&1); rc=$?
  echo "== $f rc=$rc :: $(echo "$out" | grep -v '^cgate' | tail -2 | tr '\n' '|' | cut -c1-260)"
done
