"""launch_seq_wmi.py ROOT -- start kit/post_bank_seq.py ROOT detached (Win32_Process.Create, CreateFlags 0x08000200, stdin NUL)."""
import subprocess, sys

root = sys.argv[1]
assert " " not in root and "'" not in root and '"' not in root, root
CMD = (r"cmd /c C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I F:\TanitAD-scratch\rollhist\lever3\kit\post_bank_seq.py " + root
       + r" < NUL > C:\Users\Admin\lever3\post_bank_seq.out 2>&1")
BODY = ("$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; "
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='" + CMD + "'; ProcessStartupInformation=$su}; "
        "'ReturnValue=' + $r.ReturnValue + ' ProcessId=' + $r.ProcessId")
p = subprocess.run(["powershell", "-NoProfile", "-Command", BODY], capture_output=True, text=True, encoding="utf-8", errors="replace")
print(p.stdout.strip(), p.stderr.strip())
sys.exit(0 if "ReturnValue=0" in p.stdout else 1)
