@echo off
set D=F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r
set PY=C:\Users\Admin\venvs\tanitad\Scripts\python.exe
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
cd /d %D%
%PY% -I -u %D%\build\resume_proof.py < NUL > %D%\build\resume_proof.out 2>&1
if errorlevel 1 goto proof
if not exist C:\Users\Admin\deepbank\bs4r_bt\tmp mkdir C:\Users\Admin\deepbank\bs4r_bt\tmp
call %D%\run_tests.cmd
findstr /C:"RC 0" %D%\pytest_run.rc > NUL
if errorlevel 1 goto tests
echo READ_STARTED> %D%\build\resume_chain.state
call %D%\run_bs4_read.cmd
echo CHAIN_END> %D%\build\resume_chain.rc
exit /b 0
:proof
echo STOP_PROOF> %D%\build\resume_chain.rc
exit /b 1
:tests
echo STOP_TESTS> %D%\build\resume_chain.rc
exit /b 1
