#!/usr/bin/env python3
"""hc40_trk_run.py -- launcher of B2b on the 40 HC40 logs: C1's HC40 proposals (hc40_dump.npz: token, props8 [N,64,8,3], log) -> tracked-state PARTS for vdt_dump.py --assemble.

    <navsim python> hc40_trk_run.py --hc40-dump <hc40_dump.npz> --work F:/vdactrk_trk_hc40 [--workers 2] [--dry]
Then:   vdt_dump.py --assemble <per-log dump dir> --trk-glob "F:/vdactrk_trk_hc40/trk/trk_*of*_part*.npz" --assemble-out <hc40 npz> --hc40

* REFUSES a dump log that is not in HC40.txt, a list that is not 40 logs, and an HC40.txt whose sha256 differs from HC40.sha256 (CTRL-HC40-SET).
* Resumable per log: <work>/trk/DONE_<log> ("log= n_asked= n_tracked= n_failed= wall=") present => skipped; per chunk inside trk_dump_db.py.
* <= 4 workers (default 2), one trk_dump_db.py process per log (CPU, navsim venv); a new job starts only while free commit >= --min-commit-gb (default 3.5; box rule: commit is starved).
* Tokens the DB route drops (5 s future guard) or fails are listed in <work>/trk/<log>.report.json and counted in <work>/trk_report.json -- never imputed; the assembler then lacks them and says so.
* Writes <work>/DONE_trk ("rc=<rc> tokens_tracked=<n>/<asked>") when finished (rc 0 only if every HC40 log in the dump has a DONE marker); logs in <work>/logs/.
Run it DETACHED (WMI Win32_Process.Create on a .cmd -> bash -> this script).  Does not touch F:/safehead_cache, the repo, or the GPU.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY_N = "C:/Users/Admin/navsim-crun/venv/Scripts/python.exe"
NAV = "F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896"
PK = "F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
MAPS = "E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0"
DB_ROOT = "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits"
HC40_LIST = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt"
HC40_SHA = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.sha256"


def nenv():
    e = dict(os.environ)
    e.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": f"{NAV};{PK}/refe;{PK}/eval/instruments", "TANITAD_NAVSIM_ROOT": "F:/Archive/devbox-C/navsim", "NUPLAN_MAPS_ROOT": MAPS,
              "NUPLAN_DATA_ROOT": "E:/Projects/TanitAD/data/nuplan", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8",
              "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
    return e


def free_commit_gb() -> float:
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 2**30


def db_path(log):
    for sub in ("", "trainval", "test", "mini"):
        p = os.path.join(DB_ROOT, sub, f"{log}.db")
        if os.path.exists(p):
            return p.replace("\\", "/")
    return None


def read_hc40():
    want = [x.strip() for x in open(HC40_LIST, encoding="utf-8") if x.strip()]
    got = hashlib.sha256(open(HC40_LIST, "rb").read()).hexdigest()
    rec = open(HC40_SHA, encoding="utf-8").read().split()[0]
    if got != rec:
        raise SystemExit(f"REFUSED: HC40.txt sha256 {got} != recorded {rec}")
    if len(want) != 40 or len(set(want)) != 40:
        raise SystemExit(f"REFUSED: HC40 list has {len(want)} entries / {len(set(want))} distinct, expected 40")
    return want


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hc40-dump", required=True)
    ap.add_argument("--work", default="F:/vdactrk_trk_hc40")
    ap.add_argument("--token-log", default=None, help="json token->log if the dump has no `log` key")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-commit-gb", type=float, default=3.5)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: --workers must be 1..4 (shared box)")
    want = read_hc40()
    z = np.load(a.hc40_dump, allow_pickle=False)
    tok, p8 = [str(t) for t in z["token"]], z["props8"]
    if p8.ndim != 4 or p8.shape[1:] != (64, 8, 3) or p8.shape[0] != len(tok):
        raise SystemExit(f"REFUSED: props8 shape {p8.shape} vs {len(tok)} tokens")
    if "log" in z.files:
        logs = [str(x) for x in z["log"]]
    elif a.token_log:
        m = json.load(open(a.token_log, encoding="utf-8"))
        logs = [m[t] for t in tok]
    else:
        raise SystemExit("REFUSED: the dump has no `log` key and --token-log was not given")
    by = {}
    for i, lg in enumerate(logs):
        by.setdefault(lg, []).append(i)
    extra = sorted(set(by) - set(want))
    if extra:
        raise SystemExit(f"REFUSED: dump logs not in HC40.txt: {extra[:3]} (+{max(0, len(extra) - 3)})")
    W = Path(a.work)
    (W / "dump").mkdir(parents=True, exist_ok=True)
    (W / "trk").mkdir(exist_ok=True)
    (W / "logs").mkdir(exist_ok=True)
    plan, nodb = [], []
    for lg in want:
        if lg not in by:
            continue
        db = db_path(lg)
        if db is None:
            nodb.append(lg)
        plan.append({"log": lg, "n": len(by[lg]), "db": db})
    absent = sorted(set(want) - set(by))
    print(f"HC40: {len(plan)} logs in the dump, {sum(p['n'] for p in plan)} tokens; HC40 logs absent from the dump: {len(absent)}; no DB: {len(nodb)}", flush=True)
    json.dump({"absent_from_dump": absent, "no_db": nodb, "plan": plan}, open(W / "trk_plan.json", "w"), indent=1)
    if a.dry:
        return 0
    todo = []
    for p in plan:
        lg = p["log"]
        if (W / "trk" / f"DONE_{lg}").exists() or p["db"] is None:
            continue
        dp = W / "dump" / f"{lg}.npz"
        if not dp.exists():
            ix = by[lg]
            np.savez(dp, token=np.array([tok[i] for i in ix]), props8=p8[ix], log=np.array([lg] * len(ix)))
        todo.append(p)
    running = []
    env = nenv()
    while todo or running:
        running = [(p, pr) for p, pr in running if pr.poll() is None]
        while todo and len(running) < a.workers and free_commit_gb() >= a.min_commit_gb:
            p = todo.pop(0)
            lg = p["log"]
            fo = open(W / "logs" / f"trk_{lg}.log", "w", encoding="utf-8")
            pr = subprocess.Popen([PY_N, str(HERE / "trk_dump_db.py"), "--dump", str(W / "dump" / f"{lg}.npz"), "--db", p["db"], "--log", lg, "--out", str(W / "trk")],
                                  env=env, stdout=fo, stderr=subprocess.STDOUT)
            running.append((p, pr))
            print(f"START {lg} n={p['n']} pid={pr.pid} commit_free={free_commit_gb():.1f} GB", flush=True)
        time.sleep(5)
    rep, ok = {}, True
    for p in plan:
        lg = p["log"]
        d = W / "trk" / f"DONE_{lg}"
        if d.exists():
            kv = dict(x.split("=", 1) for x in d.read_text().split())
            rep[lg] = {"asked": p["n"], "n_tracked": int(kv["n_tracked"]), "n_failed": int(kv["n_failed"]), "done": True}
        else:
            rep[lg] = {"asked": p["n"], "n_tracked": 0, "done": False}
            ok = False
    json.dump(rep, open(W / "trk_report.json", "w"), indent=1)
    n_t, n_a = sum(v["n_tracked"] for v in rep.values()), sum(v["asked"] for v in rep.values())
    (W / "DONE_trk").write_text(f"rc={0 if ok else 1} tokens_tracked={n_t}/{n_a} logs_done={sum(v['done'] for v in rep.values())}/{len(rep)}\n")
    print(f"ZZHC40TRK {n_t}/{n_a} tokens tracked, logs done {sum(v['done'] for v in rep.values())}/{len(rep)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
