@echo off
rem 2026-12-15: start4 holds this chain until L2_BCE is done and R10-H has released the dev box (see start4.sh)
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
"C:\Program Files\Git\usr\bin\bash.exe" /c/Users/Admin/l2fu_lr/kit/start4.sh lr >> C:\Users\Admin\l2fu_lr\logs\stdout.log 2>&1 < NUL
