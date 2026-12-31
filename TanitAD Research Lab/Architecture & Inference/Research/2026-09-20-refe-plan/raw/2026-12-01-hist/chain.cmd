@echo off
setlocal enabledelayedexpansion
rem PREREG_HIST chain: shards 0/3, 1/3, 2/3 SERIALLY, each through the commit gate (floor 4000 MB = max(4000, measured peak 603 + 2000), wait up to 21600 s). Resumable: finished parts and shards are skipped.
set PYTHONPATH=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896
set OMP_NUM_THREADS=1
set CUDA_VISIBLE_DEVICES=-1
set PYTHONUNBUFFERED=1
set H=E:\Projects\TanitAD-artifacts\ttcveto\hist
set PY=C:\Users\Admin\navsim-crun\venv\Scripts\python.exe
set GATE=C:\Users\Admin\venvs\driverl-eval\Scripts\python.exe
if not exist %H%\full mkdir %H%\full
echo !date! !time! CHAIN START >> %H%\chain.log
for %%S in (0 1 2) do (
  if exist %H%\full\DONE_%%Sof3 (
    echo !date! !time! shard %%S already DONE, skipped >> %H%\chain.log
  ) else (
    echo !date! !time! shard %%S start >> %H%\chain.log
    start "" /B /BELOWNORMAL /WAIT %GATE% -I E:\Projects\TanitAD-artifacts\mm\commitlog\cgate.py 4000 21600 -- %PY% %H%\ttc_dump_hist.py --shard %%S/3 --out %H%\full >> %H%\full_shard%%S.log 2>&1
    if not exist %H%\full\DONE_%%Sof3 (
      echo !date! !time! shard %%S FAILED: no DONE marker >> %H%\chain.log
      echo shard %%S no DONE marker, see full_shard%%S.log > %H%\CHAIN.FAILED
      exit /b 1
    )
    echo !date! !time! shard %%S DONE >> %H%\chain.log
  )
)
echo !date! !time! CHAIN DONE >> %H%\chain.log
echo done > %H%\CHAIN.DONE
