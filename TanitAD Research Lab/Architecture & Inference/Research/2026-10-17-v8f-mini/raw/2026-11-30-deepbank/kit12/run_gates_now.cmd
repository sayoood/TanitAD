@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d F:\TanitAD-scratch\rollhist\deepbank\kit12\tmp
set CK=F:\TanitAD-scratch\rollhist\deepbank\kit12\dscale10k_check_bs.py
set OUT=F:\TanitAD-scratch\rollhist\deepbank\kit12
set T7_CHECKER_PATH=%CK%
set T8_CHECKER_PATH=%CK%
set T9_CHECKER_PATH=%CK%
set L2B_CHECKER_PATH=%CK%
set BHD_CHECKER_PATH=%CK%
set PY=C:\Users\Admin\venvs\tanitad\Scripts\python.exe
%PY% -m pytest -q -p no:cacheprovider F:\TanitAD-scratch\rollhist\deepbank\kit11\shim_tests\test_t7_gate.py --basetemp=%OUT%\tmp\bt_t7 > %OUT%\SHIM_T7_ON_BS.txt 2>&1
echo RC %ERRORLEVEL% >> %OUT%\SHIM_T7_ON_BS.txt
%PY% -m pytest -q -p no:cacheprovider F:\TanitAD-scratch\rollhist\deepbank\kit11\shim_tests\test_t8_gate.py --basetemp=%OUT%\tmp\bt_t8 > %OUT%\SHIM_T8_ON_BS.txt 2>&1
echo RC %ERRORLEVEL% >> %OUT%\SHIM_T8_ON_BS.txt
%PY% -m pytest -q -p no:cacheprovider F:\TanitAD-scratch\rollhist\deepbank\kit11\shim_tests\test_t9_gate.py --basetemp=%OUT%\tmp\bt_t9 > %OUT%\SHIM_T9_ON_BS.txt 2>&1
echo RC %ERRORLEVEL% >> %OUT%\SHIM_T9_ON_BS.txt
%PY% -m pytest -q -p no:cacheprovider F:\TanitAD-scratch\rollhist\deepbank\kit10\test_l2b_gate.py --basetemp=%OUT%\tmp\bt_l2b > %OUT%\L2BGATE_ON_BS_CHECKER.txt 2>&1
echo RC %ERRORLEVEL% >> %OUT%\L2BGATE_ON_BS_CHECKER.txt
%PY% -m pytest -q -p no:cacheprovider F:\TanitAD-scratch\rollhist\deepbank\kit11\test_bhd_gate.py --basetemp=%OUT%\tmp\bt_bhd > %OUT%\BHDGATE_ON_BS_CHECKER.txt 2>&1
echo RC %ERRORLEVEL% >> %OUT%\BHDGATE_ON_BS_CHECKER.txt
echo DONE > %OUT%\gates_run.rc
