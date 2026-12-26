@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d F:\TanitAD-scratch\kit11_tmp
set PY=C:\Users\Admin\venvs\tanitad\Scripts\python.exe
set K=F:\TanitAD-scratch\rollhist\deepbank\kit11
set CK=F:\TanitAD-scratch\rollhist\deepbank\kit11\dscale10k_check_bhd.py
%PY% -I %K%\shim_gate_tests.py --copy-tree > %K%\shim_setup.log 2>&1
for %%N in (7 8 9) do (
  set T7_CHECKER_PATH=
  set T8_CHECKER_PATH=
  set T9_CHECKER_PATH=
  %PY% -m pytest -q -rf -p no:cacheprovider %K%\shim_tests\test_t%%N_gate.py --basetemp=F:\TanitAD-scratch\kit11_tmp\bt_shim_c%%N > %K%\SHIM_T%%N_CONTROL.txt 2>&1
  echo RC %ERRORLEVEL% >> %K%\SHIM_T%%N_CONTROL.txt
)
set T7_CHECKER_PATH=%CK%
set T8_CHECKER_PATH=%CK%
set T9_CHECKER_PATH=%CK%
for %%N in (7 8 9) do (
  %PY% -m pytest -q -rf -p no:cacheprovider %K%\shim_tests\test_t%%N_gate.py --basetemp=F:\TanitAD-scratch\kit11_tmp\bt_shim_b%%N > %K%\SHIM_T%%N_ON_BHD.txt 2>&1
  echo RC %ERRORLEVEL% >> %K%\SHIM_T%%N_ON_BHD.txt
)
echo DONE > %K%\shim_run.rc
