@echo off
setlocal EnableDelayedExpansion
call D:\tanitad\env.cmd
set "E=D:\tanitad\encdist"
set "RD=D:/tanitad/encdist/run"
set "COMMON=--run %RD% --work %RD%/rwork --refs D:/tanitad/encdist/readin/refs --code D:/tanitad/encdist/code/add173 D:/tanitad/encdist/readin/pyt"
cd /d %E%\code
echo N1-START !date! !time!
%RUNSAFE% "%PY%" -I D:\tanitad\encdist\code\box2_chain_add175.py box2
if not exist %E%\done\ALL.done (echo chain did not finish > %E%\N1_STOP.txt & echo ZZN1-STOP & exit /b 9)
if exist %RD%/preds/E1_s2_f1.npz (echo skip read E1_s2) else (
%RUNSAFE% "%PY%" -I %E%\code\encdist_read.py read --arm E1_s2 %COMMON%
set RC=!ERRORLEVEL!
echo READ-E1_s2-RC !RC! !time!
if not !RC!==0 (echo read E1_s2 rc !RC! > %E%\N1_STOP.txt & echo ZZN1-STOP & exit /b 9)
)
%RUNSAFE% "%PY%" -I %E%\code\n1_assemble.py %COMMON% --s2-result D:/tanitad/encdist/readin/ctl/RESULT_ADD173_S2.json --sel-json D:/tanitad/encdist/readin/ctl/S2_SEL.json --kf-diag D:/tanitad/encdist/readin/ctl/KF_DIAG.json
set RC=!ERRORLEVEL!
echo N1-ASSEMBLE-RC !RC! !time!
if not !RC!==0 (echo n1 assemble rc !RC! > %E%\N1_STOP.txt & echo ZZN1-STOP & exit /b 9)
echo ZZN1-DONE !date! !time! > %E%\N1_DONE.txt
echo ZZN1-DONE
