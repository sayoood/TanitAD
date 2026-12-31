@echo off
if not defined A186_KIT set "A186_KIT=F:\TanitAD-scratch\v8proof"
if not defined A186_KIT_SH set "A186_KIT_SH=/f/TanitAD-scratch/v8proof"
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
"C:\Program Files\Git\bin\bash.exe" %A186_KIT_SH%/anticopy/b2fam/drive_a186_fam.sh < NUL > %A186_KIT%\anticopy\b2fam\drive_a186_fam.out 2>&1
