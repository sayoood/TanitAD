@echo off
setlocal EnableDelayedExpansion
call D:\tanitad\env.cmd
cd /d D:\tanitad\encdist\code
echo N2-START !date! !time!
%RUNSAFE% "%PY%" -I D:\tanitad\encdist\code\n2_chain.py
set RC=!ERRORLEVEL!
echo N2-CHAIN-RC !RC! !time!
if not !RC!==0 (if not exist D:\tanitad\encdist\N2_STOP.txt echo chain rc !RC! > D:\tanitad\encdist\N2_STOP.txt)
