#!/usr/bin/env python3
"""run_repr_t7.py -- H-ST-OFFSETREPR-2 (named, v2) and H-ST-OFFSETREPR-1 (v1, beside) on T7, unattended (MM 2026-12-04).
Per arm: wait until no read7 heavy step runs (r7_roll / offset_replay / r7_read / test_t7_read; two looks 60 s apart), so this job does not start in the same
memory window as the primary read; then repr_run.py ONE arm (its own memory gate 12.5 GiB, kill < 1.0 GiB, 6 tries). Then repr_probe_v2.py (the named read) and
repr_probe.py (v1, beside), each with --keys-from T6's banked records, exactly as the cards and HANDOFF_REPR.md name them. Status: repr/REPR_T7.done (one line)."""
import os, subprocess, sys, time

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
RP = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/repr"
HEAVY = ("r7_roll.py", "offset_replay.py", "r7_read.py", "test_t7_read.py")
KEYS = ["--keys-from", "../replay/REC_T6_s0.npz", "../replay/REC_T6_s1.npz"]


def say(m):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), m, flush=True)


def read7_heavy():
    ps = subprocess.run(["powershell", "-NoProfile", "-Command",
                         "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    return [ln.strip()[:160] for ln in ps.splitlines() if any(h in ln for h in HEAVY)]


def wait_quiet(max_s=48 * 3600):
    t0 = time.time()
    while time.time() - t0 < max_s:
        a = read7_heavy()
        if not a:
            time.sleep(60)
            if not read7_heavy():
                return int(time.time() - t0)
        time.sleep(60)
    raise TimeoutError("read7 heavy steps ran for 48 h")


def finish(status):
    open(f"{RP}/REPR_T7.done", "w", encoding="utf-8").write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {status}\n")
    say(f"ZZ REPR T7 {status} ZZ")
    return 0 if status == "DONE" else 1


def main():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    for k in (0, 1):
        w = wait_quiet()
        say(f"T7_s{k}: read7 quiet after {w} s; repr_run")
        rc = subprocess.run([PY, "-I", f"{RP}/repr_run.py", f"T7_s{k}={RP}/argv_T7_s{k}_aged.txt"], cwd=RP, env=env, stdin=subprocess.DEVNULL).returncode
        if rc:
            return finish(f"REPLAY_FAIL_T7_s{k}_rc{rc}")
    for name, cmd, log in (("v2", [f"{RP}/repr_probe_v2.py", "--rec", "REPR_T7_s0.npz", "REPR_T7_s1.npz"] + KEYS + ["--out", "RESULT_REPR_PROBE_V2_T7.json", "--arm-label", "T7"], "probe_v2_T7.log"),
                           ("v1", [f"{RP}/repr_probe.py", "--rec", "REPR_T7_s0.npz", "REPR_T7_s1.npz"] + KEYS + ["--out", "RESULT_REPR_PROBE_T7.json", "--arm-label", "T7"], "probe_T7.log")):
        say(f"probe {name}: start")
        with open(f"{RP}/{log}", "a", encoding="utf-8") as fh:
            rc = subprocess.run([PY, "-I"] + cmd, cwd=RP, env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        say(f"probe {name}: rc {rc}")
        if rc:
            return finish(f"PROBE_{name}_rc{rc}")
    return finish("DONE")


if __name__ == "__main__":
    sys.exit(main())
