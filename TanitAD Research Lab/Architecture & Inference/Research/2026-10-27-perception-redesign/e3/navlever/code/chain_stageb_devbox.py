"""chain_stageb_devbox.py -- cheap poller (no torch, no GPU): waits for the stage-B smoke, applies the BRIEF's launch condition, launches the full run detached.

Condition (BRIEF deliverable 4): the smoke report exists, keys_match_all is true, and the estimated total for the 5 arms is <= 14 h.
Estimate (conservative): per arm = sum over seeds of (smoke roll wall_s / smoke n_windows) * 2397 DEV windows  +  the smoke's non-roll wall (parent, model build, panels) taken as FIXED;
5 arms; the GPU-lock queue wait is NOT included (it is not compute).
Writes NAVGATE_B_DEV_CHAIN.json beside the smoke dir: decision, estimate, and (if launched) the WMI pid.  Never launches twice (refuses when NAVGATE_B/ROLL_STATUS.txt or the .done/.ABORTED exist).
Run:  python -X utf8 chain_stageb_devbox.py            (detached; it polls every 60 s and exits after it decides, or after 24 h)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("F:/refcv9_e3/navgate_b")
SMOKE = ROOT / "NAVGATE_B_SMOKE"
NB = ROOT / "NAVGATE_B"
OUT = ROOT / "NAVGATE_B_DEV_CHAIN.json"
DEV_WINDOWS = 2397          # r9e2_dev_filter.json of the banked D1 read: n_windows_dev (70 clips)
MAX_H = 14.0
N_ARMS = 5
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
GIT_BASH = "C:/Program Files/Git/bin/bash.exe"


def estimate() -> dict:
    e = SMOKE / "GL" / "E2_SMOKE_pf"
    rep = json.loads((SMOKE / "smoke_report.json").read_text(encoding="utf-8"))
    per_arm, roll_total = 0.0, 0.0
    per_seed = {}
    for s in (0, 1):
        r = json.loads((e / f"roll_s{s}.json").read_text(encoding="utf-8"))
        n = max(int(r["n_windows"]), 1)
        per_seed[s] = {"wall_s": r["wall_s"], "n_windows": n, "s_per_window": r["wall_s"] / n}
        per_arm += r["wall_s"] / n * DEV_WINDOWS
        roll_total += r["wall_s"]
    fixed = max(rep["wall_s_both_seeds_one_clip"] - roll_total, 0.0)
    per_arm += fixed
    return {"per_seed": per_seed, "fixed_overhead_s": round(fixed, 1), "per_arm_h": round(per_arm / 3600, 2), "total_h": round(per_arm * N_ARMS / 3600, 2)}


def launch() -> int:
    cmd = (f'cmd.exe /c ""{GIT_BASH}" {ROOT}/memgate.sh {PY} -X utf8 {ROOT}/code/run_stageb_devbox.py < NUL > {ROOT}/NAVGATE_B_DEV_runner.log 2>&1"')
    ps = ("$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$args[0]; CurrentDirectory='F:\\refcv9_e3\\navgate_b'; "
          "ProcessStartupInformation=(New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200})}; "
          "Write-Output ('PID=' + $r.ProcessId + ' RC=' + $r.ReturnValue)")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps, cmd], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    return int(out.split("PID=")[1].split()[0])


def main() -> int:
    t0 = time.time()
    while time.time() - t0 < 24 * 3600:
        st = SMOKE / "ROLL_STATUS.txt"
        if st.exists() and "ZZSTAGEB-ABORTEDZZ" in st.read_text(encoding="utf-8", errors="replace"):
            OUT.write_text(json.dumps({"decision": "NOT-LAUNCHED", "why": "the smoke aborted: read NAVGATE_B_SMOKE/ROLL_STATUS.txt and GL/logs/roll.err"}, indent=1), encoding="utf-8")
            return 3
        if (SMOKE / "smoke_report.json").is_file():
            break
        time.sleep(60)
    else:
        OUT.write_text(json.dumps({"decision": "NOT-LAUNCHED", "why": "no smoke_report.json within 24 h (GPU lock never free?)"}, indent=1), encoding="utf-8")
        return 3
    rep = json.loads((SMOKE / "smoke_report.json").read_text(encoding="utf-8"))
    est = estimate()
    ok = bool(rep.get("keys_match_all")) and est["total_h"] <= MAX_H
    rec = {"decision": "LAUNCH" if ok else "NOT-LAUNCHED", "keys_match_all": rep.get("keys_match_all"), "estimate": est, "max_h": MAX_H, "t": time.strftime("%FT%T")}
    if ok and not (NB / "ROLL_STATUS.txt").exists() and not (ROOT / "NAVGATE_B_DEV.done").exists():
        rec["pid"] = launch()
        rec["runner_log"] = str(ROOT / "NAVGATE_B_DEV_runner.log")
    elif ok:
        rec["decision"] = "NOT-LAUNCHED"
        rec["why"] = "NAVGATE_B/ROLL_STATUS.txt or .done already exists: a run was started elsewhere"
    OUT.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rec, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
