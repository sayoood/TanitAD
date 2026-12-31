@echo off
if not defined A187_KIT set "A187_KIT=F:\TanitAD-scratch\v8proof"
if not defined A187_KIT_SH set "A187_KIT_SH=/f/TanitAD-scratch/v8proof"
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
"C:\Program Files\Git\bin\bash.exe" %A187_KIT_SH%/anticopy/b2fam/drive_a187_fam.sh < NUL > %A187_KIT%\anticopy\b2fam\drive_a187_fam.out 2>&1
