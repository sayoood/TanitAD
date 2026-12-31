@echo off
call D:\tanitad\env.cmd
set "PYTHONPATH="
subst F: D:\tanitad\rd188\F
%RUNSAFE% D:\tanitad\venv\Scripts\python.exe -I -B D:\tanitad\rd188\b2_reads_job.py
subst F: /D
