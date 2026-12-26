#!/usr/bin/env python3
"""mc_label_hc40.py -- B2b: tracked per-proposal NAVSIM v1.1 sub-scores for a props8 dump from a METRIC CACHE, the same score path the navtest tables used.

Mirrors raw/2026-11-20-p5c-next/p5c_prop_score.py lines 96-105 (the producer of full_C1_s*of2.jsonl): `parts = TS.load_cache_parts(CACHE, lg, t)`, `tracked = [props[k] float64]`,
`res, _ = TS.score_arms(parts, tracked, ex)`, "tr": pack(res[:64]) -- TS = eval/instruments/transp_score.py.  Here `ex = []` (no transparent arms are needed; score_arms scores
[PDM-Closed, *tracked] in one PDMScorer call, EP recomputed pairwise, so the 64 tracked sub-scores do not depend on the omitted arms).  CTRL: gate_mc.py (d) checks this against the banked table.
    mc_label_hc40.py --cache-root <metric cache root> --dump <npz token, props8, log> --out-jsonl <rows.jsonl> [--out-lab <log>.lab.npz]
Outputs: jsonl rows {token, log, tr:{nc,dac,ddc,ttc,c,ep,pdms: [64]}} (the format trk_dump_c1.load_table reads) and, with --out-lab, `token`, `tr_nc..tr_pdms` float32 [n,64] (vdt_read.py calibrate --lab-glob form).
Failures are rows {token, log, error}; counted, never dropped silently.  Resumable (tokens already in the jsonl without error are skipped).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

PK = "F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
KEYS = ("nc", "dac", "ddc", "ttc", "c", "ep", "pdms")


def free_commit_gb():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 2**30


def pack(res):
    return {k: [r[k] for r in res] for k in KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--out-lab", default=None)
    ap.add_argument("--min-commit-gb", type=float, default=3.0)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(PK, "refe"))
    sys.path.insert(0, os.path.join(PK, "eval", "instruments"))
    import transp_score as TS
    z = np.load(a.dump, allow_pickle=False)
    toks, P, logs = [str(t) for t in z["token"]], z["props8"], [str(x) for x in z["log"]]
    done = {}
    if os.path.exists(a.out_jsonl):
        for line in open(a.out_jsonl, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                done[r["token"]] = r
    t0 = time.time()
    with open(a.out_jsonl, "a", encoding="utf-8") as fo:
        for i, t in enumerate(toks):
            if t in done:
                continue
            while free_commit_gb() < a.min_commit_gb:
                time.sleep(30)
            try:
                parts = TS.load_cache_parts(a.cache_root, logs[i], t)
                tracked = [np.asarray(P[i, k], np.float64) for k in range(64)]
                res, _ = TS.score_arms(parts, tracked, [])
                assert len(res) == 64, len(res)
                rec = {"token": t, "log": logs[i], "tr": pack(res)}
                done[t] = rec
            except Exception as e:  # noqa: BLE001
                rec = {"token": t, "log": logs[i], "error": f"{type(e).__name__}: {str(e)[:200]}"}
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
    keep = [t for t in toks if t in done]
    if a.out_lab:
        arrs = {"token": np.array(keep)}
        for k in KEYS:
            arrs["tr_" + k] = np.array([done[t]["tr"][k] for t in keep], np.float32).reshape(len(keep), 64)
        np.savez(a.out_lab, **arrs)
    print(f"ZZMCLABEL labelled {len(keep)}/{len(toks)} failed {len(toks) - len(keep)} {time.time() - t0:.0f}s", flush=True)
    return 0 if len(keep) == len(toks) else 2


if __name__ == "__main__":
    sys.exit(main())
