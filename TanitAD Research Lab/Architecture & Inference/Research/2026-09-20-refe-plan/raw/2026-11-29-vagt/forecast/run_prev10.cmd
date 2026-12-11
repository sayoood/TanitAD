@echo off
rem MM 2026-12-01 ~10:55Z: extract the navtest t0 - 1.0 s frames (forecast arm frame 3; PREREG_HIST HISTORY-WEAK => 3 frames). CPU, background priority, behind the commit gate. WMI detached, stdin NUL.
echo %DATE% %TIME% START >> F:\vagt_run\forecast_frames\prev10_chain.log
"C:\Users\Admin\venvs\driverl-eval\Scripts\python.exe" -I E:\Projects\TanitAD-artifacts\mm\commitlog\cgate.py 3000 21600 -- "C:\Users\Admin\venvs\tanitad\Scripts\python.exe" -I E:\Projects\TanitAD-artifacts\vagt\forecast\extract_nt_prev10.py --out F:/vagt_run/forecast_frames/navtest_prev10 >> F:\vagt_run\forecast_frames\extract_prev10.log 2>&1 < NUL
echo %DATE% %TIME% EXIT %ERRORLEVEL% >> F:\vagt_run\forecast_frames\prev10_chain.log
exit /b 0
