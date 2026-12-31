#!/usr/bin/env python3
"""hc40_mc_run.py -- B2b launcher (METRIC-CACHE route) on the 40 HC40 logs: C1's HC40 proposals (hc40_dump.npz: token, props8 [N,64,8,3], log) ->
   (1) NAVSIM metric cache per log (mc_build_hc40.py: NAVSIM's own cache_scenarios, from the OpenScene metadata pickles of the log),
   (2) tracked per-proposal labels (mc_label_hc40.py: the p5c_prop_score / transp_score.score_arms path of the navtest tables),
   (3) tracker parts (trk_run_mc.py: trk_dump_c1.py main() UNCHANGED) in the format vdt_dump.py --assemble reads.

  <navsim python> hc40_mc_run.py --hc40-dump <hc40_dump.npz> --work F:/vdactrk_trk_hc40 [--workers 2] [--dry] [--keep-cache]
Then: vdt_dump.py --assemble <per-log dump dir> --trk-glob "F:/vdactrk_trk_hc40/trk/*/trk_*of*_part*.npz" --assemble-out <hc40 npz> --hc40
      vdt_read.py calibrate --lab-glob "F:/vdactrk_trk_hc40/lab/*.lab.npz" ...

* REFUSES a dump log not in HC40.txt, an HC40.txt whose sha256 differs from HC40.sha256, a list that is not 40 distinct logs, and a log whose metadata pickle <meta-dir>/<log>.pkl is missing.
* Resumable per log and per stage: <work>/done/DONE_{mc,lab,trk}_<log> carry row counts ("log= n_asked= n_cached=" / "n_labelled=" / "n_tracked= d0_table_mismatch="); an existing marker skips its stage.
* A stage that loses tokens is reported, never imputed: later stages run on the tokens that survived and the counts say so.  trk with d0_table_mismatch != 0 is marked TRK_IDENTITY_FAIL (rc 1).
* <= 4 workers (default 2; one log per worker), a log starts only while free commit >= --min-commit-gb (3.5).  Own temporary data: the log's metric cache (re-creatable from the metadata pickle)
  is deleted by literal path after its DONE_trk (--keep-cache to keep).  Never touches F:/safehead_cache, the repo or the GPU.
* Writes <work>/mc_report.json and <work>/DONE_all ("rc= tokens_tracked=a/b logs_done=n/m").  Run DETACHED.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY_N = "C:/Users/Admin/navsim-crun/venv/Scripts/python.exe"
NAV = "F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896"
PK = "F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
MAPS = "F:/Archive/devbox-C/navsim/data/maps"
HC40_LIST = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt"
HC40_SHA = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.sha256"


def nenv():
    e = dict(os.environ)
    e.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": f"{NAV};{PK}/refe;{PK}/eval/instruments", "TANITAD_NAVSIM_ROOT": "F:/Archive/devbox-C/navsim", "NUPLAN_MAPS_ROOT": MAPS,
              "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
    return e


def free_commit_gb():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 2**30


def read_hc40():
    want = [x.strip() for x in open(HC40_LIST, encoding="utf-8") if x.strip()]
    if hashlib.sha256(open(HC40_LIST, "rb").read()).hexdigest() != open(HC40_SHA, encoding="utf-8").read().split()[0]:
        raise SystemExit("REFUSED: HC40.txt sha256 differs from HC40.sha256")
    if len(want) != 40 or len(set(want)) != 40:
        raise SystemExit(f"REFUSED: HC40 list has {len(want)} entries / {len(set(want))} distinct, expected 40")
    return want


def sh(cmd, log):
    with open(log, "w", encoding="utf-8") as fo:
        return subprocess.run(cmd, env=nenv(), stdout=fo, stderr=subprocess.STDOUT).returncode


def kv(path):
    return dict(x.split("=", 1) for x in Path(path).read_text().split())


def do_log(a, W, lg, n_asked):
    D, L = W / "done", W / "logs"
    st = {"log": lg, "asked": n_asked}
    dump = W / "dump" / f"{lg}.npz"
    # (1) metric cache
    dmc = D / f"DONE_mc_{lg}"
    cache_lg = W / "cache" / lg
    if not dmc.exists():
        while free_commit_gb() < a.min_commit_gb:
            time.sleep(30)
        rc = sh([PY_N, str(HERE / "mc_build_hc40.py"), "--meta-dir", a.meta_dir, "--pairs", str(dump), "--cache-root", str(W / "cache"), "--log", lg], L / f"mc_{lg}.log")
        z = np.load(dump)
        have = [i for i, t in enumerate(z["token"]) if (cache_lg / "unknown" / str(t) / "metric_cache.pkl").is_file()]
        np.savez(W / "dump_ok" / f"{lg}.npz", token=z["token"][have], log=z["log"][have], props8=z["props8"][have])
        dmc.write_text(f"log={lg} n_asked={n_asked} n_cached={len(have)} rc={rc}\n")
    dok = W / "dump_ok" / f"{lg}.npz"
    st["n_cached"] = int(kv(dmc)["n_cached"])
    if st["n_cached"] == 0:
        st["stage"] = "mc: nothing cached"
        return st
    # (2) labels
    dlab = D / f"DONE_lab_{lg}"
    if not dlab.exists():
        jl = W / "tab" / f"{lg}.jsonl"
        if jl.exists():
            jl.unlink()                                         # own partial file of an interrupted run
        rc = sh([PY_N, str(HERE / "mc_label_hc40.py"), "--cache-root", str(W / "cache"), "--dump", str(dok), "--out-jsonl", str(jl), "--out-lab", str(W / "lab" / f"{lg}.lab.npz")], L / f"lab_{lg}.log")
        n = int(len(np.load(W / "lab" / f"{lg}.lab.npz")["token"])) if (W / "lab" / f"{lg}.lab.npz").exists() else 0
        dlab.write_text(f"log={lg} n_cached={st['n_cached']} n_labelled={n} rc={rc}\n")
    st["n_labelled"] = int(kv(dlab)["n_labelled"])
    if kv(dlab)["rc"] != "0":
        st["stage"] = "label incomplete (trk needs every cached token labelled): see logs"
        return st
    # (3) tracker parts
    dtr = D / f"DONE_trk_{lg}"
    if not dtr.exists():
        rc = sh([PY_N, str(HERE / "trk_run_mc.py"), "--dump", str(dok), "--label-jsonl", str(W / "tab" / f"{lg}.jsonl"), "--cache-root", str(W / "cache"), "--out", str(W / "trk" / lg)], L / f"trk_{lg}.log")
        m = W / "trk" / lg / "DONE_0of1"
        k = kv(m) if m.exists() else {}
        nt = sum(len(np.load(p)["idx"]) for p in (W / "trk" / lg).glob("trk_*of*_part*.npz"))
        dtr.write_text(f"log={lg} n_labelled={st['n_labelled']} n_tracked={nt} d0_table_mismatch={k.get('d0_table_mismatch', 'NA')} rc={rc}\n")
    k = kv(dtr)
    st.update(n_tracked=int(k["n_tracked"]), d0_table_mismatch=k["d0_table_mismatch"], rc_trk=k["rc"])
    st["ok"] = bool(k["rc"] == "0" and k["d0_table_mismatch"] == "0" and int(k["n_tracked"]) == n_asked)
    if k["d0_table_mismatch"] != "0":
        st["stage"] = "TRK_IDENTITY_FAIL"
    if not a.keep_cache and k["rc"] == "0" and k["d0_table_mismatch"] == "0" and cache_lg.is_dir() and cache_lg.parent == W / "cache" and cache_lg.name == lg:
        shutil.rmtree(cache_lg)                                  # own temporary data, literal path, re-creatable from <meta-dir>/<log>.pkl
        rep = W / "cache" / f"{lg}.mc_report.json"
        if rep.exists():
            rep.unlink()
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hc40-dump", required=True)
    ap.add_argument("--work", default="F:/vdactrk_trk_hc40")
    ap.add_argument("--meta-dir", default="F:/vdactrk_trk_hc40/navsim_logs/trainval", help="dir of the sanitised OpenScene metadata pickles <log>.pkl (mc_fetch_meta.py)")
    ap.add_argument("--token-log", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-commit-gb", type=float, default=3.5)
    ap.add_argument("--keep-cache", action="store_true")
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
    plan = [lg for lg in want if lg in by]
    nometa = [lg for lg in plan if not (Path(a.meta_dir) / f"{lg}.pkl").is_file()]
    print(f"HC40: {len(plan)} logs in the dump, {sum(len(by[l]) for l in plan)} tokens; absent from the dump: {40 - len(plan)}; no metadata pickle: {len(nometa)}", flush=True)
    W = Path(a.work)
    for s in ("dump", "dump_ok", "cache", "lab", "tab", "trk", "done", "logs"):
        (W / s).mkdir(parents=True, exist_ok=True)
    json.dump({"absent_from_dump": sorted(set(want) - set(by)), "no_metadata": nometa, "n_per_log": {l: len(by[l]) for l in plan}}, open(W / "mc_plan.json", "w"), indent=1)
    if nometa:
        raise SystemExit(f"REFUSED: no metadata pickle for {len(nometa)} logs, e.g. {nometa[:2]} (run mc_fetch_meta.py first)")
    if a.dry:
        return 0
    for lg in plan:
        dp = W / "dump" / f"{lg}.npz"
        if not dp.exists():
            ix = by[lg]
            np.savez(dp, token=np.array([tok[i] for i in ix]), log=np.array([lg] * len(ix)), props8=p8[ix])
    rep = {}
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(do_log, a, W, lg, len(by[lg])): lg for lg in plan}
        for f in cf.as_completed(futs):
            lg = futs[f]
            try:
                rep[lg] = f.result()
            except Exception as e:  # noqa: BLE001
                rep[lg] = {"log": lg, "error": f"{type(e).__name__}: {e}"}
            print("LOG", json.dumps(rep[lg]), flush=True)
    json.dump(rep, open(W / "mc_report.json", "w"), indent=1)
    n_t = sum(v.get("n_tracked", 0) for v in rep.values())
    n_a = sum(len(by[l]) for l in plan)
    ok = all(v.get("ok") for v in rep.values())
    (W / "DONE_all").write_text(f"rc={0 if ok else 1} tokens_tracked={n_t}/{n_a} logs_done={sum(bool(v.get('ok')) for v in rep.values())}/{len(plan)}\n")
    print(f"ZZHC40MC {n_t}/{n_a} tokens tracked, logs ok {sum(bool(v.get('ok')) for v in rep.values())}/{len(plan)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
