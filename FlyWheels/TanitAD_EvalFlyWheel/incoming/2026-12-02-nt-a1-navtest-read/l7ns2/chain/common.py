"""common.py -- shared helpers of the L7-NS-2 train-bank chain (dev box). Pure stdlib. Every stage imports this.
Paths are Windows-style with forward slashes; bulk data lives under W (C:), never E:.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

CHAIN = "E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns2_build/chain"
BUILD = "E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns2_build"
X2 = "E:/Projects/TanitAD-artifacts/mm/x2pod"
W = "C:/Users/Admin/l7ns2_work"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
NSPY = "C:/Users/Admin/navsim-crun/venv/Scripts/python.exe"
SSH = "C:/Windows/System32/OpenSSH/ssh.exe"
SCP = "C:/Windows/System32/OpenSSH/scp.exe"
POD_KEY = os.path.expanduser("~/.ssh/tanitad_pod")
POD = ["-i", POD_KEY, "-p", "22056", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "root@69.30.85.198"]
THOR = "tanitad-thor"
MARK = CHAIN + "/markers"
LOGS = CHAIN + "/logs"
STATUS = CHAIN + "/STATUS.txt"
MIN_FREE_GB = 10.0
for _d in (MARK, LOGS, W):
    os.makedirs(_d, exist_ok=True)


def ts():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg, name="chain"):
    line = f"{ts()} {msg}"
    print(line, flush=True)
    with open(f"{LOGS}/{name}.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(text):
    """Per-script status line (status/<script>.txt); the driver (chain.py) composes STATUS.txt from them every minute."""
    os.makedirs(CHAIN + "/status", exist_ok=True)
    prog = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    tmp = f"{CHAIN}/status/{prog}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{ts()}  {text}\n")
    os.replace(tmp, f"{CHAIN}/status/{prog}.txt")


def marker(name, text=""):
    with open(f"{MARK}/{name}", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{ts()} {text}\n")


def has(name):
    return os.path.exists(f"{MARK}/{name}")


def free_gb(path="C:/"):
    return shutil.disk_usage(path).free / 2 ** 30


def need_free(stage, extra_gb=0.0):
    """Stop (SystemExit 40 + marker STOPPED_C_LOW) when C: would drop below MIN_FREE_GB (+ the stage's own expected growth)."""
    f = free_gb("C:/")
    if f - extra_gb < MIN_FREE_GB:
        marker("STOPPED_C_LOW", f"{stage}: C: free {f:.1f} GB, need {MIN_FREE_GB + extra_gb:.1f}")
        status(f"STOPPED {stage}: C: free {f:.1f} GB < {MIN_FREE_GB + extra_gb:.1f} GB floor")
        log(f"STOP {stage}: C: free {f:.1f} GB", "chain")
        sys.exit(40)
    return f


def md5(path, buf=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def sh(cmd, logname=None, timeout=None, env=None, cwd=None):
    """Run a command list with stdin=NUL, capture to log (if given); return (rc, text)."""
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, env=env, cwd=cwd)
    txt = p.stdout.decode("utf-8", "replace")
    if logname:
        with open(f"{LOGS}/{logname}.log", "a", encoding="utf-8") as f:
            f.write(f"{ts()} $ {' '.join(map(str, cmd))[:600]}\n{txt[-4000:]}\nrc={p.returncode}\n")
    return p.returncode, txt


def load_tokens():
    d = json.load(open(f"{BUILD}/trainbank/TRAINBANK_TOKENS.json", encoding="utf-8"))
    return d


def delete_logged(path, why):
    """Delete one file or directory tree by literal absolute path; log (path, size). Only ever called for this chain's own re-pullable copies."""
    assert path.startswith(W + "/") and len(path) > len(W) + 3, path
    if not os.path.exists(path):
        return 0
    if os.path.isdir(path):
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
        shutil.rmtree(path)
    else:
        size = os.path.getsize(path)
        os.remove(path)
    with open(f"{CHAIN}/DELETIONS.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{ts()}\t{path}\t{size}\t{why}\n")
    log(f"deleted {path} ({size} B): {why}")
    return size


def mem_gb():
    """(available RAM GB, free commit GB) via GlobalMemoryStatusEx (ullAvailPageFile = commit limit - committed)."""
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 30, m.ullAvailPageFile / 2 ** 30


CONTROLS = W + "/controls"
os.makedirs(CONTROLS, exist_ok=True)
V11 = "F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896"
VENDOR = BUILD + "/vendor_r8ns_navtrain"
BANK = W + "/bank"
