@echo off
call D:\tanitad\env.cmd
cd /d D:\tanitad\add176\smoke_code
echo SMOKE-START %date% %time%
"%PY%" -I add176_eval_reencode.py --arm E0 --max-clips 1 --out-cache D:/tanitad/add176/smoke/cache_E0
echo SMOKE-E0-RC %ERRORLEVEL%
"%PY%" -I add176_eval_reencode.py --arm E1_s0 --lora D:/tanitad/encdist/run/E1_s0/lora_head_E1_s0.pt --lora-sha256 a13d99db565b4fd19ee6b7f585296c5b6031da2e5f3dd529c48da30e4122df42 --max-clips 1 --out-cache D:/tanitad/add176/smoke/cache_E1_s0
echo SMOKE-E1-RC %ERRORLEVEL%
echo SMOKE-DONE %date% %time%
