@echo off
rem 2026-12-14: memory gate for scoring from the MEASURED peak of Level 2's own scoring run (7,579 MB over 223 samples, 3 arms, mm/commitlog/commit_20261202T1835.tsv), not the training estimate. 8200 x 1.1 = 9020 MB.
set "PATH=C:\Program Files\Git\usr\bin;%PATH%"
set "L2_TRAIN_EST_MB=8200"
"C:\Program Files\Git\usr\bin\bash.exe" /c/Users/Admin/l2bce/kit/l2bce_chain.sh >> C:\Users\Admin\l2bce\logs\stdout.log 2>&1 < NUL
