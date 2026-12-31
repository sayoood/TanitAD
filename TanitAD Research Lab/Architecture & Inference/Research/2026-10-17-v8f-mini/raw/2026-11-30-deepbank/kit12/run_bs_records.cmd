@echo off
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\kit12\bs_records.py eval < NUL > F:\TanitAD-scratch\rollhist\deepbank\kit12\records_eval.log 2>&1
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\kit12\bs_records.py ckptproc < NUL > F:\TanitAD-scratch\rollhist\deepbank\kit12\records_ckptproc.log 2>&1
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\kit12\bs_records.py resume < NUL > F:\TanitAD-scratch\rollhist\deepbank\kit12\records_resume.log 2>&1
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u -I F:\TanitAD-scratch\rollhist\deepbank\kit12\bs_records.py assemble < NUL > F:\TanitAD-scratch\rollhist\deepbank\kit12\records_assemble.log 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\kit12\records_assemble.rc
