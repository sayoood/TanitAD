"""launch_waiter_wmi.py -- start kit/relaunch_after_s0.py detached (Win32_Process.Create, CreateFlags 0x08000200, stdin NUL)."""
import subprocess, sys

CMD = r"cmd /c C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I F:\TanitAD-scratch\rollhist\lever3\kit\relaunch_after_s0.py < NUL"
BODY = ("$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; "
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='" + CMD + "'; ProcessStartupInformation=$su}; "
        "'ReturnValue=' + $r.ReturnValue + ' ProcessId=' + $r.ProcessId")
p = subprocess.run(["powershell", "-NoProfile", "-Command", BODY], capture_output=True, text=True, encoding="utf-8", errors="replace")
print(p.stdout.strip(), p.stderr.strip())
sys.exit(0 if "ReturnValue=0" in p.stdout else 1)
