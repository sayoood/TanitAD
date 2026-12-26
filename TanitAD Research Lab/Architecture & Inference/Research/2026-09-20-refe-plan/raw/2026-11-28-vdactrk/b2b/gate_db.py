#!/usr/bin/env python3
"""G0-TRK-DB -- identity gate of the DB route (trk_dump_db.py) against the metric-cache route (F:/vdactrk_trk_c1/full, G0-TRK-C1 PASS) on NAVTEST tokens.  CPU only, NAVSIM venv.

Orchestrator (one process; subprocesses for the dump / labeller so a crash leaves a log):
  1. dump S  = C1's banked navtest proposals (trk_dump_c1.PROPOSALS) of the first --n sorted tokens (the order trk_dump_c1 --limit uses): token, props8, log.
  2. DB route on S                       -> <work>/db_route/            (trk_dump_db.py, the navtest DBs)
  3. DB route on S with props8 ROLLED by one proposal index (deliberate regression)  -> <work>/db_shift/
  4. sh_label.py on S, one log at a time  -> <work>/lab/<log>.lab.npz (tr_dac)
  5. compare.   (a) states vs the cache route within TOL_XY / TOL_H on EVERY proposal (raw_xyh, trk_xyh, origin, vp),   (b) d0 (DB-route NAVSIM DAC on tracked states) == sh_label tr_dac,
     (c) the regression arm FAILS (a).   Also reported: bit-identity, d0 vs the C1 table, coverage.
Tolerance, with source: trk_verify_c1.py:156-160 judges the DET re-dump BIT-IDENTICAL (np.array_equal); trk_verify_c1.py:140 reports the share of xy differences > 1e-4 m for the float32 trk20
comparison (float32 eps ~1e-5 m at 100 m).  Here both routes are float64, so the bar is TOL_XY = 1e-4 m / TOL_H = 1e-4 rad (modulo 2 pi) with the bit-identity flag reported alongside.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trk_dump_c1 as T  # noqa: E402

NAV = "F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896"
PK = "F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
MAPS = "E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0"
DB_ROOT = "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits"
SH_LABEL = "F:/safehead_cache/code_x150/sh_label.py"      # read-only; run in place (it imports sh_lib beside it)
REF_FULL = "F:/vdactrk_trk_c1/full"
TOL_XY, TOL_H = 1e-4, 1e-4


def nenv():
    e = dict(os.environ)
    e.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": f"{NAV};{PK}/refe;{PK}/eval/instruments", "TANITAD_NAVSIM_ROOT": "F:/Archive/devbox-C/navsim", "NUPLAN_MAPS_ROOT": MAPS,
              "NUPLAN_DATA_ROOT": "E:/Projects/TanitAD/data/nuplan", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8",
              "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
    return e


def load_parts(d, pat="trk_*of*_part*.npz", only=None):
    """-> {token: dict(origin, vp, raw_xyh, trk_xyh, d0, d1)}; with `only` (set of tokens) parts without any are not fully read."""
    out = {}
    for p in sorted(Path(d).glob(pat)):
        z = np.load(p)
        toks = [str(t) for t in z["token"]]
        sel = [j for j, t in enumerate(toks) if only is None or t in only]
        if not sel:
            continue
        arr = {k: z[k] for k in ("origin", "vp", "raw_xyh", "trk_xyh", "d0", "d1")}
        for j in sel:
            out[toks[j]] = {k: v[j] for k, v in arr.items()}
    return out


def hdiff(a, b):
    d = a - b
    return np.abs(np.arctan2(np.sin(d), np.cos(d)))


def cmp_states(ref, db, toks):
    """per-token max abs diffs and bit-identity over the proposals' states."""
    worst = {"raw_xy": 0.0, "raw_h": 0.0, "trk_xy": 0.0, "trk_h": 0.0, "origin": 0.0, "vp": 0.0}
    bit = True
    per_tok = {}
    n_bad_prop = 0
    n_prop = 0
    for t in toks:
        r, d = ref[t], db[t]
        m = {"raw_xy": float(np.abs(r["raw_xyh"][..., :2] - d["raw_xyh"][..., :2]).max()), "raw_h": float(hdiff(r["raw_xyh"][..., 2], d["raw_xyh"][..., 2]).max()),
             "trk_xy": float(np.abs(r["trk_xyh"][..., :2] - d["trk_xyh"][..., :2]).max()), "trk_h": float(hdiff(r["trk_xyh"][..., 2], d["trk_xyh"][..., 2]).max()),
             "origin": float(np.abs(r["origin"] - d["origin"]).max()), "vp": float(np.abs(r["vp"] - d["vp"]).max())}
        for k, v in m.items():
            worst[k] = max(worst[k], v)
        bit &= all(np.array_equal(r[k], d[k]) for k in ("raw_xyh", "trk_xyh", "origin", "vp"))
        # per proposal: worst of xy over raw+trk and heading over raw+trk
        pxy = np.maximum(np.abs(r["trk_xyh"][..., :2] - d["trk_xyh"][..., :2]).max(axis=(1, 2)), np.abs(r["raw_xyh"][..., :2] - d["raw_xyh"][..., :2]).max(axis=(1, 2)))
        ph = np.maximum(hdiff(r["trk_xyh"][..., 2], d["trk_xyh"][..., 2]).max(axis=1), hdiff(r["raw_xyh"][..., 2], d["raw_xyh"][..., 2]).max(axis=1))
        bad = (pxy > TOL_XY) | (ph > TOL_H)
        n_bad_prop += int(bad.sum())
        n_prop += bad.size
        per_tok[t] = {**m, "n_bad_proposals": int(bad.sum())}
    ok = n_bad_prop == 0 and worst["origin"] <= TOL_XY and worst["vp"] <= TOL_XY
    return {"worst": worst, "bit_identical": bool(bit), "n_proposals": n_prop, "n_proposals_outside_tol": n_bad_prop, "pass": bool(ok and n_prop > 0), "per_token": per_tok}


def run(cmd, log, env):
    with open(log, "w", encoding="utf-8") as fo:
        return subprocess.run(cmd, env=env, stdout=fo, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="F:/vdactrk_trk_hc40/g0trkdb")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--skip-run", action="store_true", help="re-compare existing outputs only")
    a = ap.parse_args()
    W = Path(a.work)
    for s in ("run", "dump", "db_route", "db_shift", "lab", "verify"):
        (W / s).mkdir(parents=True, exist_ok=True)
    env = nenv()
    PY = sys.executable

    prp = np.load(T.PROPOSALS, allow_pickle=True)
    tok = [str(t) for t in prp["token"]]
    logs_all, dac_tab = T.load_table(tok)
    order = sorted(range(len(tok)), key=lambda i: tok[i])[: a.n]
    toks = [tok[i] for i in order]
    logs = [logs_all[i] for i in order]
    p8 = prp["proposals"][order].astype(np.float32)
    S = W / "dump" / "S.npz"
    np.savez(S, token=np.array(toks), props8=p8, log=np.array(logs))
    np.savez(W / "dump" / "S_shift.npz", token=np.array(toks), props8=np.roll(p8, 1, axis=1), log=np.array(logs))
    if not a.skip_run:
        t0 = time.time()
        rc1 = run([PY, str(HERE / "trk_dump_db.py"), "--dump", str(S), "--out", str(W / "db_route")], W / "run" / "db_route.log", env)
        rc2 = run([PY, str(HERE / "trk_dump_db.py"), "--dump", str(W / "dump" / "S_shift.npz"), "--out", str(W / "db_shift")], W / "run" / "db_shift.log", env)
        rcl = []
        for lg in dict.fromkeys(logs):
            ix = [i for i, x in enumerate(logs) if x == lg]
            dp = W / "lab" / f"{lg}.dump.npz"
            np.savez(dp, token=np.array([toks[i] for i in ix]), props8=p8[ix])
            lp = W / "lab" / f"{lg}.lab.npz"
            if not lp.exists():
                db = next(f"{DB_ROOT}/{s}/{lg}.db".replace("//", "/") for s in ("", "trainval", "test", "mini") if os.path.exists(f"{DB_ROOT}/{s}/{lg}.db"))
                rcl.append(run([PY, SH_LABEL, "--dump", str(dp), "--db", db, "--out", str(lp), "--workers", "1"], W / "run" / f"label_{lg}.log", env))
        print(f"runs done rc db_route={rc1} db_shift={rc2} label={rcl} wall={time.time() - t0:.0f}s", flush=True)

    ref = load_parts(REF_FULL, only=set(toks))
    db = load_parts(W / "db_route")
    sh = load_parts(W / "db_shift")
    res = {"n_asked": len(toks), "tokens": toks, "tol_xy_m": TOL_XY, "tol_heading_rad": TOL_H,
           "tolerance_source": "trk_verify_c1.py:156-160 (DET bit-identical, np.array_equal) and :140 (1e-4 m xy threshold); both routes float64 here"}
    res["coverage"] = {"ref_cache_route": len(ref), "db_route": len(db), "db_shift_route": len(sh),
                       "db_missing": [t for t in toks if t not in db], "ref_missing": [t for t in toks if t not in ref]}
    both = [t for t in toks if t in ref and t in db]
    # (a)
    res["a_states_vs_cache_route"] = cmp_states(ref, db, both)
    # (b)
    lab = {}
    for lg in dict.fromkeys(logs):
        lp = W / "lab" / f"{lg}.lab.npz"
        if lp.exists():
            z = np.load(lp)
            for t, row in zip(z["token"], z["tr_dac"]):
                lab[str(t)] = row
    bt = [t for t in both if t in lab]
    n_eq = sum(int((db[t]["d0"].astype(np.float32) == lab[t]).sum()) for t in bt)
    n_eq_tab = sum(int((db[t]["d0"] == dac_tab[tok.index(t)]).sum()) for t in both)
    n_eq_ref = sum(int((db[t]["d0"] == ref[t]["d0"]).sum()) for t in both)
    res["b_dac_vs_sh_label"] = {"n_tokens": len(bt), "n_proposals": 64 * len(bt), "n_equal": n_eq, "pass": bool(len(bt) > 0 and n_eq == 64 * len(bt)),
                                "tokens_without_label": [t for t in both if t not in lab],
                                "d0_db_vs_C1_table_equal": f"{n_eq_tab}/{64 * len(both)}", "d0_db_vs_cache_route_d0_equal": f"{n_eq_ref}/{64 * len(both)}"}
    # (c) regression arm: DB route with props rolled by one proposal index must FAIL (a)
    sb = [t for t in toks if t in ref and t in sh]
    c = cmp_states(ref, sh, sb) if sb else None
    res["c_regression_arm_props_rolled_by_1"] = {"n_tokens": len(sb), "a_result": None if c is None else {k: c[k] for k in ("worst", "bit_identical", "n_proposals", "n_proposals_outside_tol", "pass")},
                                                 "expected": "a_result.pass == False", "pass": bool(c is not None and not c["pass"] and c["n_proposals_outside_tol"] > 0)}
    full_cov = len(db) == len(toks) and len(ref) == len(toks)
    res["verdict"] = "PASS" if (res["a_states_vs_cache_route"]["pass"] and res["b_dac_vs_sh_label"]["pass"] and res["c_regression_arm_props_rolled_by_1"]["pass"] and full_cov) else "FAIL"
    res["verdict_note"] = "" if full_cov else "coverage incomplete: see coverage.db_missing (tokens dropped by the DB route are NOT counted as agreement)"
    (W / "verify" / "g0trkdb.json").write_text(json.dumps(res, indent=1))
    a_, b_, c_ = res["a_states_vs_cache_route"], res["b_dac_vs_sh_label"], res["c_regression_arm_props_rolled_by_1"]
    md = f"""# G0-TRK-DB (DB route vs metric-cache route, navtest)
verdict: **{res['verdict']}** {res['verdict_note']}
- tokens asked {len(toks)}; cache route {len(ref)}; DB route {len(db)}; DB-shift {len(sh)}
- (a) states vs cache route, tol {TOL_XY} m / {TOL_H} rad: {a_['n_proposals'] - a_['n_proposals_outside_tol']}/{a_['n_proposals']} proposals inside; bit-identical={a_['bit_identical']}; worst {a_['worst']}; pass={a_['pass']}
- (b) d0 == sh_label tr_dac: {b_['n_equal']}/{b_['n_proposals']} (tokens {b_['n_tokens']}); vs C1 table {b_['d0_db_vs_C1_table_equal']}; vs cache-route d0 {b_['d0_db_vs_cache_route_d0_equal']}; pass={b_['pass']}
- (c) regression arm (props rolled by 1): proposals outside tol {None if c_['a_result'] is None else c_['a_result']['n_proposals_outside_tol']}/{None if c_['a_result'] is None else c_['a_result']['n_proposals']}; (a) fails as required: {c_['pass']}
"""
    (W / "verify" / "g0trkdb.md").write_text(md, encoding="utf-8")
    print(md)
    (W / "DONE_gate").write_text(f"rc=0 verdict={res['verdict']}\n")


if __name__ == "__main__":
    main()
