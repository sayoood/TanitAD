#!/bin/bash
# MM 2026-12-02. Runs the gate-closure test set on an export of the tip with hf_mint_workers1.patch applied (mintable HF + --vagt-workers 1 for the three HF profiles).
#   bash verify_tip_patch.sh <refe dir of a patched export> <work dir for tmp>
set -u
R="$1"; W="$2"; S=E:/Projects/TanitAD-artifacts
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
cd "$R" || exit 9
echo "profiles: $(CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 $PY -I -c "import sys; sys.path.insert(0, r'$(cygpath -w "$R")'); import launch_gate as L, vagt_gate as V; P=L.PROFILES; print(len(P), [(n, P[n]['mintable'], P[n]['required_flags'].get('--vagt-workers')) for n in sorted(P) if n.startswith('refe_vagt')])")"
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(cygpath -w "$R")"
export TMP="$W/tmp" TEMP="$W/tmp" TMPDIR="$W/tmp"; mkdir -p "$W/tmp"
for f in test_div_gate test_dose_gate test_field_p7_profile test_rep_gate test_s1zsm_gate test_safehead_ds test_scorer1p6_gate test_scorerft_profile test_vdac_gate test_launch_gate tests/test_vagt_gate tests/test_agent_head tests/test_forecast_head tests/test_forecast_train tests/test_zg_forecast tests/test_vagt_gate_forecast test_l2_data test_l2_gate test_l2_oof test_l2_train; do
  args=""; [ $f = test_launch_gate ] && args="--static --no-banked"
  PYRUN=""
  case $f in test_l2_oof|tests/*) PYRUN="-m pytest -q -p no:cacheprovider";; esac
  [ $f = tests/test_vagt_gate ] && { PYRUN=""; args="--scratch $W/gfx"; }      # a plain argparse script (its docstring), not a pytest module: pytest gives INTERNALERROR rc 3 (MM 12-02, first run)
  out=$(C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I $S/mm/commitlog/cgate.py 7000 7200 -- $PY $PYRUN $f.py $args 2>&1); rc=$?
  echo "== $f rc=$rc :: $(echo "$out" | grep -v '^cgate' | tail -2 | tr '\n' '|' | cut -c1-260)"
done
