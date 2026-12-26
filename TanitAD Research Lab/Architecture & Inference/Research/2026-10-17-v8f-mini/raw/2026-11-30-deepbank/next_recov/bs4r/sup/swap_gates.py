"""swap_gates.py -- wait for the end of headfit BS4_s0, then stop my own supervisor and read driver (by PID, checked by command line) in the pause before the next step and start the supervisor
again with the new memory gates (14.5 GiB to start, stop below 6.0). Finished steps are skipped by the driver."""
import os, subprocess, sys, time

H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r"; S = "C:/Users/Admin/deepbank/sup"
SUP, DRV, FIT = (42884, 43532), (43612, 35476), (60168, 23520)
MARK = {p: "deepbank\\sup\\sup.py" for p in SUP} | {p: "bs4r/run_bs4_read.py" for p in DRV}


def cmdline(pid):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (r.stdout or "").strip()


def say(s):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)


t0 = time.time()
while not os.path.isfile(H + "/HEADFIT_BS4_s0.json") or any("headfit.py" in cmdline(p) for p in FIT):
    if time.time() - t0 > 2400:
        say("no finished head fit after 40 min; nothing changed"); sys.exit(2)
    if not any("headfit.py" in cmdline(p) for p in FIT) and not os.path.isfile(H + "/HEADFIT_BS4_s0.json"):
        say("the head fit ended without a result; going on with the swap"); break
    time.sleep(8)
say("head fit finished: " + (open(H + "/HEADFIT_BS4_s0.json", encoding="utf-8").read()[:60].replace("\n", " ") if os.path.isfile(H + "/HEADFIT_BS4_s0.json") else "no file"))
for p in SUP + DRV:
    c = cmdline(p)
    if MARK[p] not in c:
        say(f"pid {p} is not mine any more or gone ({c[:80]!r}); left alone"); continue
    r = subprocess.run(["taskkill", "/F", "/PID", str(p)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    say(f"stopped {p} rc {r.returncode}")
time.sleep(5)
left = [p for p in SUP + DRV if MARK[p] in cmdline(p)]
if left:
    say(f"still running: {left}; not relaunched"); sys.exit(3)
r = subprocess.run([sys.executable, "-I", S + "/launch_wmi.py", S + "/run_sup.cmd"], capture_output=True, text=True, encoding="utf-8", errors="replace")
say("relaunch: " + r.stdout.strip()); sys.exit(r.returncode)
