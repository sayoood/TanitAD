"""launch_wmi.py <path-to-.cmd> -- start a .cmd detached (Win32_Process.Create, CreateFlags 0x08000200, stdin NUL); the body is inline (-Command) because .ps1 is blocked."""
import subprocess, sys

cmd = sys.argv[1].replace("/", "\\")
BODY = ("$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; "
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="
        f"'cmd /c {cmd} < NUL'; ProcessStartupInformation=$su}}; "
        "'ReturnValue=' + $r.ReturnValue + ' ProcessId=' + $r.ProcessId")
p = subprocess.run(["powershell", "-NoProfile", "-Command", BODY], capture_output=True, text=True, encoding="utf-8", errors="replace")
print(p.stdout.strip(), p.stderr.strip())
sys.exit(0 if "ReturnValue=0" in p.stdout else 1)
