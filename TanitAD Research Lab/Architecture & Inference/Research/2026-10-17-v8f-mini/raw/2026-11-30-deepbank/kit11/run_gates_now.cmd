@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d F:\TanitAD-scratch\kit11_tmp
set CK=F:\TanitAD-scratch\rollhist\deepbank\kit11\dscale10k_check_bhd.py
set OUT=F:\TanitAD-scratch\rollhist\deepbank\kit11
set T7_CHECKER_PATH=%CK%
set T8_CHECKER_PATH=%CK%
set T9_CHECKER_PATH=%CK%
set L2B_CHECKER_PATH=%CK%
set PY=C:\Users\Admin\venvs\tanitad\Scripts\python.exe
%PY% -m pytest -q -p no:cacheprovider F:\TanitAD-scratch\rollhist\deepbank\kit7\test_t7_gate.py --basetemp=F:\TanitAD-scratch\kit11_tmp\bt_t7 > %OUT%\T7GATE_ON_BHD_CHECKER.txt 2>&1
echo RC %ERRORLEVEL% >> %OUT%\T7GATE_ON_BHD_CHECKER.txt
%PY% -m pytest -q -p no:cacheprovider F:\TanitAD-scratch\rollhist\deepbank\kit8\test_t8_gate.py --basetemp=F:\TanitAD-scratch\kit11_tmp\bt_t8 > %OUT%\T8GATE_ON_BHD_CHECKER.txt 2>&1
echo RC %ERRORLEVEL% >> %OUT%\T8GATE_ON_BHD_CHECKER.txt
%PY% -m pytest -q -p no:cacheprovider F:\TanitAD-scratch\rollhist\deepbank\kit9\test_t9_gate.py --basetemp=F:\TanitAD-scratch\kit11_tmp\bt_t9 > %OUT%\T9GATE_ON_BHD_CHECKER.txt 2>&1
echo RC %ERRORLEVEL% >> %OUT%\T9GATE_ON_BHD_CHECKER.txt
%PY% -m pytest -q -p no:cacheprovider F:\TanitAD-scratch\rollhist\deepbank\kit10\test_l2b_gate.py --basetemp=F:\TanitAD-scratch\kit11_tmp\bt_l2b > %OUT%\L2BGATE_ON_BHD_CHECKER.txt 2>&1
echo RC %ERRORLEVEL% >> %OUT%\L2BGATE_ON_BHD_CHECKER.txt
echo DONE > %OUT%\gates_run.rc
