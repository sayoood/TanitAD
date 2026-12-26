#!/bin/bash
# MM 2026-12-18: R10-RL kit evofix lanes on a scratch export of tip 4d4376ae.
#  CAND = patched script + patched tests (whole file) -> must be green
#  MUT  = TIP script + patched tests (whole file)     -> the two new tests must be the only failures
W=C:/Users/Admin/r10rl_wip/evofix; T=$W/tree; PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$(cygpath -w $T/stack)"
cd $T/stack
echo "== CAND"; $PY -m pytest -q -p no:cacheprovider --basetemp $W/bt_cand tests/test_r10rl_thor_kit.py 2>&1 | tail -6
cp $W/r10rl_prelaunch.sh.orig $T/stack/scripts/r10rl_prelaunch.sh
echo "== MUT"; $PY -m pytest -q -p no:cacheprovider --basetemp $W/bt_mut tests/test_r10rl_thor_kit.py 2>&1 | grep -E '^(FAILED|ERROR)|passed|failed' | tail -8
cp $W/new/r10rl_prelaunch.sh $T/stack/scripts/r10rl_prelaunch.sh
echo "ZZEVOFIX-LANES-DONE"
