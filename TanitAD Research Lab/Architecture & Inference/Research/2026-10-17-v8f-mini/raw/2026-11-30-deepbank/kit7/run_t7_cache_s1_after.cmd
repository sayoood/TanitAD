@echo off
set PYTHONUNBUFFERED=1
set PYTHONDONTWRITEBYTECODE=1
set CUDA_VISIBLE_DEVICES=-1
cd /d C:\Users\Admin\deepbank
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u F:\TanitAD-scratch\rollhist\deepbank\kit7\wait_any_newer.py 1796345349 C:/Users/Admin/deepbank/t7_cache_s0.rc C:/Users/Admin/deepbank/t7_chain.rc < NUL >> C:\Users\Admin\deepbank\t7_cache_s1.out 2>&1
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -u F:\TanitAD-scratch\rollhist\deepbank\kit7\t7_cache.py s1 < NUL >> C:\Users\Admin\deepbank\t7_cache_s1.out 2>&1
echo RC %ERRORLEVEL% > C:\Users\Admin\deepbank\t7_cache_s1.rc
