@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
set TMP=C:\Users\Admin\deepbank\bs4r_bt\tmp
set TEMP=C:\Users\Admin\deepbank\bs4r_bt\tmp
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -m pytest -q -p no:cacheprovider --basetemp C:/Users/Admin/deepbank/bs4r_bt/full test_bs4_read.py < NUL > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\pytest_run.log 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\pytest_run.rc
