#!/bin/bash
# usage: run_t8_tests.sh <tag>   (whole file, CPU, basetemp on C:)
TAG="${1:-run}"
T="C:/Users/Admin/deepbank/tree_recov/stack"
export CUDA_VISIBLE_DEVICES=-1
export PYTHONUTF8=1
export PYTHONPATH="C:\\Users\\Admin\\deepbank\\tree_recov\\stack;C:\\Users\\Admin\\deepbank\\tree_recov\\stack\\tests;C:\\Users\\Admin\\deepbank\\tree_recov"
cd "F:/TanitAD-scratch/rollhist/deepbank/kit8" || exit 9
/c/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q -s -p no:cacheprovider --rootdir "F:/TanitAD-scratch/rollhist/deepbank/kit8" --basetemp="C:/Users/Admin/t8_tmp/bt_$TAG" test_t8_speed_v1.py 2>&1 | tail -${TAILN:-40}
