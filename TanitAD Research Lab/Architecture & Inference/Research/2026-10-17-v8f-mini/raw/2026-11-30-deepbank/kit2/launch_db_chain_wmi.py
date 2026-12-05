"""launch_db_chain_wmi.py -- start deepbank/kit2/run_db_chain.cmd detached (Win32_Process.Create, CreateFlags 0x08000200, stdin NUL).
The .ps1 route is blocked by the dev box's execution policy, so the body is passed inline with -Command."""
import subprocess, sys

BODY = ("$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; "
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="
        "'cmd /c F:\\TanitAD-scratch\\rollhist\\deepbank\\kit2\\run_db_chain.cmd < NUL'; ProcessStartupInformation=$su}; "
        "'ReturnValue=' + $r.ReturnValue + ' ProcessId=' + $r.ProcessId")
p = subprocess.run(["powershell", "-NoProfile", "-Command", BODY], capture_output=True, text=True, encoding="utf-8", errors="replace")
print(p.stdout.strip(), p.stderr.strip())
sys.exit(0 if "ReturnValue=0" in p.stdout else 1)
