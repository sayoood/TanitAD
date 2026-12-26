@echo off
call D:\tanitad\env.cmd
set "PYTHONPATH="
%RUNSAFE% D:\tanitad\venv\Scripts\python.exe -I -B D:\tanitad\a191\code\b2_a191_job.py --phase detect
