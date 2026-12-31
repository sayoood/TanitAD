@echo off
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/vdactrk/post/post_vdac.sh >> F:\vdactrk_run\logs\post_stdout.log 2>&1 < NUL
