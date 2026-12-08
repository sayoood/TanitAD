@echo off
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
set PYX=C:\Users\Admin\venvs\tanitad\Scripts\python.exe
set K=F:\TanitAD-scratch\rollhist\deepbank
set T=F:\TanitAD-scratch\rollhist\deepbank\l2b_kit_tmp
cd /d C:\Users\Admin\deepbank
%PYX% -u -I %K%\kit10\dry_mint_plumbing_l2b.py mutants clean < NUL > %K%\kit10\DRY_PLUMBING_L2B_MUTANTS.txt 2>&1
%PYX% -u -I %K%\kit10\test_l2b_chain_dry.py < NUL > %K%\kit10\CHAIN_DRY_RESULT_L2B.txt 2>&1
%PYX% -u -I %K%\kit10\test_l2b_chain_dry.py --mutants < NUL >> %K%\kit10\CHAIN_DRY_RESULT_L2B.txt 2>&1
set T7_CHECKER_PATH=%K%\kit10\dscale10k_check_l2b.py
%PYX% -m pytest -q -p no:cacheprovider %K%\kit7\test_t7_gate.py --basetemp=%T%\bt_t7 < NUL > %K%\kit10\T7GATE_ON_L2B_CHECKER.txt 2>&1
set T7_CHECKER_PATH=
set T8_CHECKER_PATH=%K%\kit10\dscale10k_check_l2b.py
%PYX% -m pytest -q -p no:cacheprovider %K%\kit8\test_t8_gate.py --basetemp=%T%\bt_t8 < NUL > %K%\kit10\T8GATE_ON_L2B_CHECKER.txt 2>&1
set T8_CHECKER_PATH=
set T9_CHECKER_PATH=%K%\kit10\dscale10k_check_l2b.py
%PYX% -m pytest -q -p no:cacheprovider %K%\kit9\test_t9_gate.py --basetemp=%T%\bt_t9 < NUL > %K%\kit10\T9GATE_ON_L2B_CHECKER.txt 2>&1
set T9_CHECKER_PATH=
%PYX% -m pytest -q -p no:cacheprovider %K%\kit10\test_l2b_gate.py --basetemp=%T%\bt_l2b < NUL > %K%\kit10\TEST_L2B_GATE_RESULT.txt 2>&1
echo RC %ERRORLEVEL% > %K%\kit10\gates_run.rc
