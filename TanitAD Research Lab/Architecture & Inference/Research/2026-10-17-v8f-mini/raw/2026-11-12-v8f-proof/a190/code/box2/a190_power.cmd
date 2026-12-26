@echo off
call D:\tanitad\env.cmd
set "PYTHONPATH="
subst F: D:\tanitad\rd188\F
D:\tanitad\venv\Scripts\python.exe -I -B D:\tanitad\a190\code\b2_a190_job.py --phase power --root D:/tanitad/a190/power
subst F: /D
