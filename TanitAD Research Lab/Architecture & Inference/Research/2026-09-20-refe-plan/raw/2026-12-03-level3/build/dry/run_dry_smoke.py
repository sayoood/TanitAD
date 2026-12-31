"""Level 3 CPU DRY smoke on real C1 + <= 8 real pool tokens, 2 steps (no GPU).  Samples the dev box's commit charge every 2 s while the trainer runs and writes dry/dry_peak.json.
Run it only through cgate.py.  Usage: python run_dry_smoke.py <out_dir> [batch] [threads]"""
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

BUILD = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1])
BATCH = sys.argv[2] if len(sys.argv) > 2 else "2"
THREADS = sys.argv[3] if len(sys.argv) > 3 else "8"


class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def commit_used_mb():
    m = _MS()
    m.dwLength = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return (m.ullTotalPageFile - m.ullAvailPageFile) / 2 ** 20, m.ullAvailPageFile / 2 ** 20


samples, stop = [], threading.Event()


def sampler():
    while not stop.is_set():
        samples.append(commit_used_mb())
        time.sleep(2)


C1 = "RANDOM-INIT-ViT-L-no-C1-checkpoint-on-disk"
argv = ["--index", "E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv", "--ckpt", C1, "--ckpt-sha256", "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4",
        "--calib-table", "F:/vdactrk_meta/calib_table_564.json", "--calib", "table", "--out", str(OUT), "--seed", "0", "--arms", "s0", "--steps", "2000", "--lr", "5e-05", "--lora-lr", "5e-05",
        "--warmup", "50", "--weight-decay", "0.01", "--lora-weight-decay", "0.0", "--train-scene-proj", "0", "--batch", BATCH, "--micro-batch", "1", "--grad-ckpt", "1", "--gamma", "2.0",
        "--save-steps", "0,2", "--red-seed", "20261127", "--trunk-precision", "fp32", "--scorer-precision", "fp32", "--tf32", "off", "--io-threads", THREADS, "--device", "cpu", "--smoke-steps", "2"]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", L3_DRY_ROWS="8", PYTHONIOENCODING="utf-8")
base, _ = commit_used_mb()
th = threading.Thread(target=sampler, daemon=True)
th.start()
t0 = time.time()
shim = BUILD / "dry" / "dry_entry.py"
r = subprocess.run([sys.executable, str(shim), *argv], env=env, cwd=str(BUILD))
stop.set()
th.join()
peak = max(s[0] for s in samples) if samples else None
(BUILD / "dry").mkdir(exist_ok=True)
(BUILD / "dry" / "dry_peak.json").write_text(json.dumps({"rc": r.returncode, "wall_s": round(time.time() - t0, 1), "commit_used_mb_before": round(base), "commit_used_mb_peak": round(peak) if peak else None,
                                                         "commit_delta_peak_mb": round(peak - base) if peak else None, "min_free_commit_mb": round(min(s[1] for s in samples)) if samples else None,
                                                         "n_samples": len(samples), "batch": BATCH, "threads": THREADS}, indent=1), encoding="utf-8")
sys.exit(r.returncode)
