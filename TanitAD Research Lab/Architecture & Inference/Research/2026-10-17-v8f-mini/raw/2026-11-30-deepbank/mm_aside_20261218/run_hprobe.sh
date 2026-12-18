#!/bin/bash
# PREREG_HPROBE, run by hand after codecarry.rc (MM, 2026-12-18). CPU, numpy only.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=-1
cd /f/TanitAD-scratch/rollhist/deepbank/next_recov/codecarry || exit 9
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
date -u
$PY -I -X utf8 hprobe.py --selftest > hprobe_selftest.out 2>&1; echo "selftest rc $?"; tail -c 300 hprobe_selftest.out
$PY -I -X utf8 hprobe.py BS4 BS4_s0 BS4_s1 > hprobe_BS4.out 2>&1; echo "BS4 rc $?"; date -u
$PY -I -X utf8 hprobe.py BS BS_s0 BS_s1 > hprobe_BS.out 2>&1; echo "BS rc $?"; date -u
