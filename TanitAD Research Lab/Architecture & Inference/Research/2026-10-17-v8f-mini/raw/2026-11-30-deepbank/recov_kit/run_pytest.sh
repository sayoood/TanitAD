#!/bin/bash
# usage: run_pytest.sh <tag> <test file> [more pytest args...]   (whole file; never -k)
TAG="$1"; shift
ROOT="F:/TanitAD-scratch/rollhist/recov/tree_recov"
export CUDA_VISIBLE_DEVICES=-1
export PYTHONUTF8=1
export PYTHONPATH="F:\\TanitAD-scratch\\rollhist\\recov\\tree_recov\\stack;F:\\TanitAD-scratch\\rollhist\\recov\\tree_recov"
cd "$ROOT/stack" || exit 9
/c/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp="C:/Users/Admin/recov_tmp/bt_$TAG" "$@" 2>&1 | tail -${TAILN:-25}
