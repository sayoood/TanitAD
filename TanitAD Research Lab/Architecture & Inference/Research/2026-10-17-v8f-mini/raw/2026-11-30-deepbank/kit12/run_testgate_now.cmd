@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d F:\TanitAD-scratch\rollhist\deepbank\kit12\tmp
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -m pytest -q -p no:cacheprovider F:\TanitAD-scratch\rollhist\deepbank\kit12\test_bs_gate.py --basetemp=F:\TanitAD-scratch\rollhist\deepbank\kit12\tmp\bt_gate > F:\TanitAD-scratch\rollhist\deepbank\kit12\TEST_BS_GATE_RESULT.txt 2>&1
echo RC %ERRORLEVEL% >> F:\TanitAD-scratch\rollhist\deepbank\kit12\TEST_BS_GATE_RESULT.txt
