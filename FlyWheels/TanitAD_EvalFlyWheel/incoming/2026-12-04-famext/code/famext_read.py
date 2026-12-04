#!/usr/bin/env python3
"""famext_read -- reads the two missing families (DISTANCE KEEPING, STRATEGIC) for one or two bridge seams on the tokens whose NAVSIM metric cache is on disk.
It is a SEPARATE read: it calls famext.py, writes its own JSON, and does not touch x2_read.py / x3_read.py / any family table they or
paired_families_navsim.py produce.  CPU only.  One process, ~0.1 s per token for the cache decode.

    TANITEVAL_ROOT=<repo>/taniteval  REFE_EVAL_DIR=<REFe eval/>  TANITAD_REPO=<repo with stack/ + taniteval/>
    python famext_read.py read --inputs navtest_inputs.json.gz --arm A1=seam_R8_LEGAL.npz [--base A0=seam_R8_LEGAL.npz]
        --cache-dir <.../metric_cache_navtest>  [--layout nested|flat] [--max-tokens N] --out FAMEXT.json

layout nested = <cache-dir>/<log_name>/unknown/<token>/metric_cache.pkl (the pod / Thor tree); flat = <cache-dir>/<token>.pkl (a pulled fixture).
A control that does not read its known value => status INVALID, no table (PREREG sec. 6 rule of the X2 reader).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import famext as FX  # noqa: E402


def commit_guard(min_gb: float = 5.5, max_wait_s: int = 600) -> float:
    """dev-box rule: free commit charge >= 5.5 GB before a heavy step (no-op off Windows)"""
    if os.name != "nt":
        return float("inf")
    import ctypes
    t0 = time.time()
    while True:
        buf = ctypes.create_string_buffer(64)
        ctypes.c_uint32.from_buffer(buf).value = 64
        ctypes.windll.kernel32.GlobalMemoryStatusEx(buf)
        gb = ctypes.c_uint64.from_buffer(buf, 32).value / 2 ** 30
        if gb >= min_gb:
            return gb
        if time.time() - t0 > max_wait_s:
            raise SystemExit(f"COMMIT-LOW: {gb:.2f} GB free commit < {min_gb} GB")
        time.sleep(15)


def cache_path(root: str, layout: str, log: str, token: str) -> str:
    return str(Path(root) / f"{token}.pkl") if layout == "flat" else str(Path(root) / log / "unknown" / token / "metric_cache.pkl")


def load_seam(path):
    z = np.load(path, allow_pickle=False)
    src = [str(s) for s in z["source"]] if "source" in z.files else ["model"] * len(z["token"])
    return {str(t): np.asarray(z["poses"][i], np.float64) for i, t in enumerate(z["token"]) if src[i] != "cv_standin"}


def _j(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def run(inputs, arms: dict, base: str, cache_dir: str, layout: str = "nested", max_tokens: int = 0) -> dict:
    t0 = time.time()
    lm, nc = FX.load_taniteval()
    sf = FX.load_strategic()
    exp = json.load(gzip.open(inputs, "rt", encoding="utf-8"))["tokens"]
    seams = {n: load_seam(p) for n, p in arms.items()}
    toks = sorted(set.intersection(*[set(s) for s in seams.values()]))
    toks = [t for t in toks if exp[t].get("human_future_poses") is not None and os.path.exists(cache_path(cache_dir, layout, exp[t]["log_name"], t))]
    if max_tokens:
        toks = toks[:max_tokens]
    if not toks:
        return {"status": "INVALID", "reason": "no token has a seam row, a logged future AND a metric-cache file"}
    # the analytic controls first (a control that fails = no table)
    sys.path.insert(0, str(HERE.parent / "tests"))
    import test_famext as TF
    ctrl = TF.controls(FX)
    reg = TF.regression_arms(FX)
    ctrl_ok = all(ctrl.values()) and (reg["safe_plan_headway_ok"] and reg["safe_plan_ttc_ok"] and not reg["plan_into_lead_headway_ok"] and not reg["plan_into_lead_ttc_ok"])
    res = {"instrument": "famext (DISTANCE KEEPING + STRATEGIC on the refc NAVSIM bridge)", "tier": FX.TIER, "evidence_class": "MEASURED (ours); logged agent tracks + logged human future",
           "estimator": "navsim_ci.paired_log_cluster_bootstrap / log_cluster_bootstrap: single-stage token mean, cluster log_name, B 2000, seed 0, nuplan_drive sensitivity, >= 8 clusters; "
                        "answers 'another draw of LOGS' only (training variance H-ESTIM-SEED-1 and inference variance are not measured here)",
           "controls": {"analytic": ctrl, "regression_arms_read_red": {k: v for k, v in reg.items()}, "all_ok": bool(ctrl_ok)}, "arms": list(arms), "base": base,
           "inputs": {"navtest_inputs": str(inputs), "seams": {n: str(p) for n, p in arms.items()}, "cache_dir": str(cache_dir), "layout": layout}}
    if not ctrl_ok:
        res["status"] = "INVALID"
        res["reason"] = "a control did not read its known value: " + json.dumps({k: v for k, v in ctrl.items() if not v})
        return res
    logs = np.array([exp[t]["log_name"] for t in toks])
    cmd = np.array([int(np.argmax(exp[t]["ego_statuses"][-1]["driving_command"])) for t in toks])
    human = np.array([exp[t]["human_future_poses"] for t in toks], np.float64)
    v0 = np.array([float(np.hypot(*exp[t]["ego_statuses"][-1]["ego_velocity"])) for t in toks])
    tracks, n_agents, fwd = [], [], [0, 0]
    for t, lg in zip(toks, logs):
        tk = FX.scene_tracks_ego(FX.load_scene(cache_path(cache_dir, layout, lg, t)))
        tracks.append(tk)
        n_agents.append(len(tk["ids"]))
        for a in range(len(tk["ids"])):                                         # frame sanity: an agent in my lane ahead should mostly move forward in the t0 frame
            c = tk["centers"][a]
            if 0 < c[0, 0] < 40 and abs(c[0, 1]) < 2 and np.isfinite(c[10]).all():
                fwd[0] += 1
                fwd[1] += int(c[10, 0] > c[0, 0])
    res["tokens"] = {"n": len(toks), "n_logs": len(set(logs.tolist())), "command_counts": {sf.CA.CMD_NAMES[i]: int((cmd == i).sum()) for i in range(4)},
                     "n_tokens_with_any_vehicle_or_bicycle": int(sum(1 for n in n_agents if n)), "full_navtest": len(toks) == 12146,
                     "frame_sanity_in_lane_agents_moving_forward": {"n": fwd[0], "forward": fwd[1], "note": "diagnostic only; the exact ego-frame reconstruction of the export's human future from the cache could NOT be reproduced (see README gaps)"}}
    cols = {}
    for n, s in seams.items():
        plans = np.array([s[t] for t in toks])
        rows = [FX.scene_rows(plans[i, :, :2], human[i, :, :2], tracks[i], v0[i]) for i in range(len(toks))]
        cols[n] = FX.table_from_rows(rows)
    res["distance_keeping"] = {}
    for n in seams:
        res["distance_keeping"][n] = FX.dk_family(cols[n], logs, cols[base] if (base in cols and n != base) else None)
    res["strategic"] = {}
    for n, s in seams.items():
        plan = np.array([s[t] for t in toks])
        b = base if (base in seams and n != base) else None
        sfam = FX.strategic_family(sf, cmd, logs, plan, human, plan_base=(np.array([seams[b][t] for t in toks]) if b else None), gt_base=human if b else None)
        sfam.pop("_columns", None)
        res["strategic"][n] = sfam
    res["status"] = "OK" if len(toks) == 12146 else "OK-SUBSET (a fixture, not the navtest read: the bars need the FULL split)"
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("read")
    r.add_argument("--inputs", required=True)
    r.add_argument("--arm", action="append", required=True)
    r.add_argument("--base", default="")
    r.add_argument("--cache-dir", required=True)
    r.add_argument("--layout", default="nested", choices=("nested", "flat"))
    r.add_argument("--max-tokens", type=int, default=0)
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    arms = dict(x.split("=", 1) for x in a.arm)
    bn = ""
    if a.base:
        bn, bp = a.base.split("=", 1)
        arms[bn] = bp
    commit_guard()
    res = run(a.inputs, arms, bn, a.cache_dir, a.layout, a.max_tokens)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=_j), encoding="utf-8")
    print("ZZFAMEXT_DONE", a.out, res["status"])
    return 0 if str(res["status"]).startswith("OK") else 1


if __name__ == "__main__":
    sys.exit(main())
