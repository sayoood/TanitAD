#!/bin/bash
# usage: run_suite.sh <tree-dir> <tag>   -- runs the 44 target test files in full, CPU only
set -u
TREE="$1"; TAG="$2"; A=/c/Users/Admin/v8proof_a186_drive/a197
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$TREE/stack" || exit 9
mkdir -p "$A/bt_$TAG"
C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp="$A/bt_$TAG" --junitxml="$A/junit_$TAG.xml" -rfEs $(cat "$A/${LIST:-testfiles.txt}") > "$A/suite_$TAG.log" 2>&1
echo "rc=$?" >> "$A/suite_$TAG.log"
