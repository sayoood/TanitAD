@echo off
if not defined A188_KIT set "A188_KIT=F:\TanitAD-scratch\v8proof"
if not defined A188_KIT_SH set "A188_KIT_SH=/f/TanitAD-scratch/v8proof"
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
"C:\Program Files\Git\bin\bash.exe" %A188_KIT_SH%/anticopy/b2fam/drive_a188_fam.sh < NUL > %A188_KIT%\anticopy\b2fam\drive_a188_fam.out 2>&1
