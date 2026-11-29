"""launch_smoke_wmi.py ARM ROOT -- start kit/smoke_guarded.py ARM ROOT detached (Win32_Process.Create, CreateFlags 0x08000200, stdin NUL)."""
import subprocess, sys

arm, root = sys.argv[1], sys.argv[2]
extra = " ".join(sys.argv[3:])                     # e.g. --sc-dir C:/Users/Admin/lever3/runs/D3K_s0/selfcheck (no spaces, no quotes)
assert "'" not in extra and '"' not in extra, extra
CMD = (r"cmd /c C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I F:\TanitAD-scratch\rollhist\lever3\kit\smoke_guarded.py "
       + arm + " " + root + (" " + extra if extra else "") + r" < NUL > C:\Users\Admin\lever3\smoke_guard_" + arm + ".out 2>&1")
BODY = ("$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; "
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='" + CMD + "'; ProcessStartupInformation=$su}; "
        "'ReturnValue=' + $r.ReturnValue + ' ProcessId=' + $r.ProcessId")
p = subprocess.run(["powershell", "-NoProfile", "-Command", BODY], capture_output=True, text=True, encoding="utf-8", errors="replace")
print(p.stdout.strip(), p.stderr.strip())
sys.exit(0 if "ReturnValue=0" in p.stdout else 1)
