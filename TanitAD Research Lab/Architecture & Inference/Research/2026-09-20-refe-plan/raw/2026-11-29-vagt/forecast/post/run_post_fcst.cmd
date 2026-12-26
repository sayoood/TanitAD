@echo off
rem VAGT-FORECAST post-training driver (post_fcst.sh). Detach via WMI (CMDFILE = this file, CreateFlags 0x08000200). Resumable: relaunch after any stop.
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
if not exist F:\vagt_forecast_run\post\logs mkdir F:\vagt_forecast_run\post\logs
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/vagt/forecast/post/post_fcst.sh >> F:\vagt_forecast_run\post\logs\post_stdout.log 2>&1 < NUL
