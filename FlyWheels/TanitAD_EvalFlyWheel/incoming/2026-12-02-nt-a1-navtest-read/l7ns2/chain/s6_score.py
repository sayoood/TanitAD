"""S6 scoring. Mode `k6`: K6 scorer identity (the banked pod fan's first 50 sample tokens re-scored on this box with the sample metric cache vs the banked per-candidate scores, <= 1e-4).
Mode `bank`: score the 5,000 x 149 bank fans with fan_headroom.py score (the E-NS-HEAD scorer, UNCHANGED) in the navsim venv, <= 6 workers, resumable per token; then K7.
Needs: k6 -> S1b.DONE ; bank -> S4.DONE and S5.DONE."""
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

SCORER = X2 + "/fanhead_build/code/fan_headroom.py"
REFE = X2 + "/fanhead_build/ship/refe"
BRIDGE = W + "/gpu/lgs_tree/taniteval/taniteval/bench/navsim/bridge.py"
BANKED_FAN = X2 + "/fanhead_out/workspace/r8ns/nt/x2x3/fanhead/roll_fh12478/bridge/fan_R8_LEGAL.npz"
BANKED_SCORES = X2 + "/fanhead_out/workspace/r8ns/nt/x2x3/fanhead/scores_s0"
SAMPLE_CACHE = W + "/sample/nsexp/r8sel_navtrain/metric_cache_navtrain_sample"
BANK_CACHE = W + "/exp_bank/r8sel_navtrain/metric_cache_navtrain_sample"
SUBS = ("nc", "dac", "ep", "ttc", "c", "ddc", "pdms")
ENVN = dict(os.environ, PYTHONPATH=V11, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")


def score(fan, cache, out, workers, extra=()):
    cmd = [NSPY, SCORER, "score", "--fan-npz", fan, "--cache-dir", cache, "--refe-dir", REFE, "--bridge-py", BRIDGE, "--out", out, "--workers", str(workers)] + list(extra)
    return sh(cmd, "s6_score", timeout=12 * 3600, env=ENVN)


#: MM 2026-12-04 fix: the first K6 attempt scored with the POD-built sample cache, whose pickles hold PosixPath objects that cannot be
#: unpickled on Windows (all 50 tokens: "NotImplementedError: cannot instantiate 'PosixPath'"), so nothing was compared. K6's job is to
#: show that the pipeline the BANK uses (a dev-box-built metric cache + this scorer) reproduces the pod's sample scores. So K6 now builds
#: the metric cache for its 50 sample tokens ON THIS BOX with the same tool and arguments as S4, then scores with it.
K6_DIR = W + "/k6"
K6_TOK = K6_DIR + "/K6_SAMPLE50_TOKENS.json"
K6_EXP = K6_DIR + "/exp/r8sel_navtrain"
K6_CACHE = K6_EXP + "/metric_cache_navtrain_sample"
SAMPLE_TOKENS = X2 + "/l7ns0_build/inputs/NAVTRAIN_SAMPLE_TOKENS.json"


def k6_token_file(toks):
    """A FIXED-schema file for the K6 tokens, cut from the sample file (the loader checks FIXED, count, token_log and the sorted sha)."""
    sys.path.insert(0, VENDOR)
    from navtrain_common import sha256_tokens
    d = json.load(open(SAMPLE_TOKENS, encoding="utf-8"))
    st = sorted(toks)
    logs = [ln for ln in d["log_names"] if ln in {d["token_log"][t] for t in st}]
    city = list(d["map_locations"])
    assert len(city) == 1, d["map_locations"]
    doc = {"rule": "K6: the first 50 tokens of the banked pod fan order, cut from " + os.path.basename(SAMPLE_TOKENS), "status": "FIXED",
           "target_tokens": len(st), "min_tokens": 1, "target_reached": True, "count": len(st), "n_logs": len(logs),
           "sha256_sorted_tokens": sha256_tokens(st), "tokens": st, "log_names": logs, "token_log": {t: d["token_log"][t] for t in st},
           "per_log": [r for r in d["per_log"] if r.get("log") in set(logs)], "map_locations": {city[0]: len(st)},
           "parent_sha256_sorted_tokens": d["sha256_sorted_tokens"], "tool": "s6_score.py k6"}
    os.makedirs(K6_DIR, exist_ok=True)
    json.dump(doc, open(K6_TOK, "w", encoding="utf-8"), indent=1)
    return doc


def k6_build_cache():
    """The 50 tokens' metric cache on this box: navtrain_cache_score.py cache via run_cache_smoke.py (MIN_TOKENS lowered; everything else
    the tool's own), the S4 arguments with the sample's copied log pickles as --data."""
    n = sum(1 for _, _, fs in os.walk(K6_CACHE) for f in fs if f == "metric_cache.pkl") if os.path.isdir(K6_CACHE) else 0
    if n >= 50:
        return 0
    os.makedirs(K6_EXP, exist_ok=True)
    cmd = [PY, f"{BUILD}/code/run_cache_smoke.py", "--min-tokens", "1", "cache", "--profile", "devbox", "--sample", K6_TOK, "--split", "navtrain",
           "--nv-py", NSPY, "--v11-tree", V11, "--exp", K6_EXP, "--data", W + "/sample/openscene", "--maps", "C:/Users/Admin/navsim-crun/data/maps",
           "--wrap", f"{BUILD}/code/w3_ef/navsim_v1_win.py", "--w3-code", f"{BUILD}/code/w3_ef", "--out", K6_DIR + "/cache_out", "--label", "r8sel_k6_sample50"]
    rc, txt = sh(cmd, "s6_score", timeout=3 * 3600, cwd=VENDOR)
    log(f"K6 cache build rc={rc}: {txt[-300:]}", "s6_score")
    return rc


def k6():
    if has("S6a.DONE"):
        return
    out = W + "/scores_k6"
    z = np.load(BANKED_FAN)
    toks = [str(t) for t in z["token"]][:50]
    k6_token_file(toks)
    crc = k6_build_cache()
    rc, txt = score(BANKED_FAN, K6_CACHE, out, 2, ["--limit", "50"])
    log(f"K6 score rc={rc}: {txt[-200:]}", "s6_score")
    worst, per, miss = 0.0, [], []
    for t in toks:
        pa, pb = f"{out}/{t}.npz", f"{BANKED_SCORES}/{t}.npz"
        if not (os.path.exists(pa) and os.path.exists(pb)):
            miss.append(t)
            continue
        a, b = np.load(pa), np.load(pb)
        d = max(float(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max()) for k in SUBS)
        per.append(d)
        worst = max(worst, d)
    rec = {"control": "K6 scorer identity: 50 sample tokens re-scored on the dev box vs the banked pod per-candidate scores (s0)", "n_tokens": len(toks), "n_compared": len(per),
           "n_missing": len(miss), "max_abs_diff_any_sub_score": worst, "tol": 1e-4, "keys": list(SUBS), "scorer": SCORER, "score_rc": rc,
           "cache": "DEV-BOX-BUILT for these 50 tokens (the bank's pipeline: same tool + arguments as S4)", "cache_dir": K6_CACHE, "cache_build_rc": crc,
           "token_file": K6_TOK, "attempt_note": "attempt 1 (pod-built cache) failed to unpickle PosixPath on Windows; nothing was compared",
           "pass": bool(len(per) == 50 and not miss and worst <= 1e-4)}
    json.dump(rec, open(f"{CONTROLS}/K6.json", "w", encoding="utf-8"), indent=1)
    marker("S6a.DONE" if rec["pass"] else "S6a.K6_FAILED", f"K6 max diff {worst}")
    status(f"K6 {'PASS' if rec['pass'] else 'FAIL'} max diff {worst:.3g}")


def bank():
    if has("S6b.DONE"):
        return
    for need in ("S4.DONE", "S5.DONE"):
        if not has(need):
            raise SystemExit(f"S6b needs {need}")
    need_free("S6b", 1.0)
    fan = f"{W}/fans/bank/fan_R8_LEGAL.npz"
    out = W + "/scores_bank"
    t0 = time.time()
    rc, txt = score(fan, BANK_CACHE, out, 6)
    log(f"S6b score rc={rc}: {txt[-300:]}", "s6_score")
    z = np.load(fan)
    toks = [str(t) for t in z["token"]]
    idx = {}
    for p in glob.glob(BANK_CACHE + "/**/metric_cache.pkl", recursive=True):
        idx[os.path.basename(os.path.dirname(p))] = p
    nan, shape_bad, no_file, no_cache = 0, 0, 0, 0
    own, orc = [], []
    for i, t in enumerate(toks):
        if t not in idx:
            no_cache += 1
        p = f"{out}/{t}.npz"
        if not os.path.exists(p):
            no_file += 1
            continue
        s = np.load(p)
        if any(s[k].shape != (149,) for k in SUBS):
            shape_bad += 1
            continue
        if any(not np.isfinite(s[k]).all() for k in SUBS):
            nan += 1
            continue
        own.append(float(s["pdms"][int(z["sel_idx"][i])]))
        orc.append(float(s["pdms"].max()))
    rec = {"control": "K7 coverage", "n_tokens": len(toks), "n_candidates": 149, "n_score_files_missing": no_file, "n_nonfinite_tokens": nan, "n_bad_shape": shape_bad,
           "n_tokens_without_metric_cache_entry": no_cache, "n_metric_cache_entries": len(idx), "score_rc": rc, "wall_s": round(time.time() - t0, 1),
           "info_only_not_a_result": {"own_pdms_x100_mean_all5000_in_sample": round(100 * float(np.mean(own)), 3) if own else None,
                                      "oracle_pdms_x100_mean": round(100 * float(np.mean(orc)), 3) if orc else None,
                                      "note": "descriptive; the in-sample SAME/SHIFT reading is made on the check subset by the read stage, unpaired log-cluster bootstrap"},
           "pass": bool(len(toks) == 5000 and not no_file and not nan and not shape_bad and not no_cache and rc == 0)}
    json.dump(rec, open(f"{CONTROLS}/K7.json", "w", encoding="utf-8"), indent=1)
    marker("S6b.DONE" if rec["pass"] else "S6b.K7_FAILED", f"K7 pass={rec['pass']}")
    status(f"S6b K7 {'PASS' if rec['pass'] else 'FAIL'}")


if __name__ == "__main__":
    {"k6": k6, "bank": bank}[sys.argv[1]]()
