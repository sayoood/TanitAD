#!/bin/bash
# G-SUITE of the landed commit against its parent (CPU only)
H=/home/nvidia/hact; C=$(cat $H/COMMIT.every); C12=${C:0:12}; T=$H/tree_$C12; PY=/home/nvidia/venvs/tanitad-train/bin/python; mkdir -p $H/gate/suite_$C12
export HACT_PYTEST_DIR=/home/nvidia/gate_fix_2224/pytest_pkgs PYTHONDONTWRITEBYTECODE=1
nice -n 12 $PY $T/stack/scripts/hact2_gate.py suite --tree $T --baseline $H/tree_base --commit $C --want-tree $(cat $H/WANT_$C12) --out $H/gate/suite_$C12 --workers ${1:-5}
rc=$?; [ $rc = 0 ] && cp $H/gate/suite_$C12/G-SUITE.json $H/gate/G-SUITE_$C12.json; echo "ZZHACT_SUITE_END rc $rc"
