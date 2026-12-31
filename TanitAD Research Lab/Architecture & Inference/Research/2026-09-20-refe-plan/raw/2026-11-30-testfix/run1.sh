#!/bin/bash
# usage: run1.sh <root> <test>
R="$1"; T="$2"
PK="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
mkdir -p "$R/tmp/$T"; W=$(cygpath -w "$R/tmp/$T")
cd "$R/$PK/refe" || exit 9
env -u MSYS_NO_PATHCONV CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TMP="$W" TEMP="$W" TMPDIR="$W" timeout 1500 C:/Users/Admin/venvs/tanitad/Scripts/python.exe $T.py < /dev/null > "/e/Projects/TanitAD-artifacts/testfix/log_$T.txt" 2>&1
echo "rc=$?" >> "/e/Projects/TanitAD-artifacts/testfix/log_$T.txt"
