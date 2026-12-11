"""Block until the shared dev-box GPU is idle (copy of the rule in _rlfan_work/wait_idle.py: used VRAM < 3,500 MiB, no PAT job process, 4 polls 15 s apart).
Gives up (exit 1) after MAX_WAIT_S so a busy GPU never makes this smoke wait unboundedly (token budget)."""
import subprocess
import sys
import time

MAX_MIB = 3500
MAX_WAIT_S = 600
PAT = ("ladder_eval_diag", "scorer_finetune", "rl_fan_dump", "onpolicy_dump", "train.py", "eval_checkpoint", "lgdiag", "v8f_mini_train", "refcv", "fan_dump", "run_bridge")


def used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    lines = out.strip().splitlines()
    return int(lines[0]) if lines and lines[0].strip().isdigit() else 10 ** 9


def others():
    ps = "Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' } | ForEach-Object { $_.CommandLine }"
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
    return [ln for ln in out.splitlines() if any(p in ln for p in PAT) and "wait_idle" not in ln]


idle, t0 = 0, time.time()
while True:
    u, o = used_mib(), others()
    idle = idle + 1 if (u < MAX_MIB and not o) else 0
    print(f"[wait_idle] used {u} MiB, other GPU-job processes {len(o)}, idle polls {idle}", flush=True)
    if idle >= 4:
        sys.exit(0)
    if time.time() - t0 > MAX_WAIT_S:
        sys.exit(1)
    time.sleep(15)
