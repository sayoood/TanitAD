#!/usr/bin/env python3
"""Pool-scale human-plan control (R10-RL C3 at pool scale).  CPU only.  One plan per token (the human knots) through OnlineLabeller(pdm).
Modes:  run   (score tokens, resumable CSV)   summarize   smoke (compare with a stage-0 dump's lab_human)
Probe helpers are imported from r10rl_probe (index_metric_cache, make_labeller); TERMS from refcv10_labeller."""
import argparse, csv, hashlib, json, os, sys, time, types
import numpy as np

TREE = os.environ.get("TREE", "/home/nvidia/r8ns/nt/r10rl_tree")
for p in (TREE + "/stack/scripts", TREE + "/stack", TREE + "/taniteval"):
    if p not in sys.path:
        sys.path.insert(0, p)
TERMS = ("nc", "dac", "ttc", "c", "ep")


def probe():
    import r10rl_probe as P
    return P


def load_tokens(a):
    tl = json.load(open(a.tokens_file))
    toks = tl["tokens"] if isinstance(tl, dict) else tl
    if a.tokens_from_human:
        toks = list(json.load(open(a.human)).keys())
    return list(toks)


def index_roots(P, roots, want):
    idx = {}
    for r in roots.split(","):
        for k, v in P.index_metric_cache(r, want).items():
            idx.setdefault(k, v)
    return idx


def cmd_run(a):
    P = probe()
    human = json.load(open(a.human))
    toks = load_tokens(a)
    idx = index_roots(P, a.metric_cache, set(toks))
    if a.per_log:
        by = {}
        for t in toks:
            by.setdefault(idx.get(t, ("?",))[0], []).append(t)
        sel = []
        for lg in sorted(by):
            sel += sorted(by[lg], key=lambda t: hashlib.sha256(t.encode()).hexdigest())[:a.per_log]
        toks = sel
    if a.limit:
        toks = sorted(toks, key=lambda t: hashlib.sha256(t.encode()).hexdigest())[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    csvp = os.path.join(a.out, "scores.csv")
    done = set()
    if os.path.isfile(csvp):
        done = {r["token"] for r in csv.DictReader(open(csvp))}
    todo = [t for t in toks if t not in done]
    na = types.SimpleNamespace(label_backend="pdm", label_workers=a.workers, pdm_code_dir=a.pdm_code_dir, label_timeout=900.0, label_python=a.label_python)
    lab = P.make_labeller(na)
    lab.max_fail_frac = 1.0                     # failures are COUNTED as refused below, never skipped silently
    new = not os.path.isfile(csvp)
    f = open(csvp, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["token", "log_name", "status"] + list(TERMS))
    t0, nref, nsc = time.time(), 0, 0
    B = a.batch
    for i in range(0, len(todo), B):
        chunk = todo[i:i + B]
        metas, kn, ok_t = [], [], []
        for t in chunk:
            log, path = idx.get(t, ("?", None))
            if path is None or t not in human:
                w.writerow([t, log, "REFUSED_no_cache_or_human"] + [""] * 5); nref += 1; continue
            metas.append({"log_name": log, "token": t, "path": path}); kn.append(np.asarray(human[t], np.float64)[None]); ok_t.append(t)
        if metas:
            try:
                labels, mask, info = lab.label(metas, np.stack(kn))
            except Exception as e:
                for t, m in zip(ok_t, metas):
                    w.writerow([t, m["log_name"], "REFUSED_labeller_error"] + [""] * 5); nref += 1
                print("batch error", type(e).__name__, str(e)[:200], flush=True)
                lab.close(); lab = P.make_labeller(na); lab.max_fail_frac = 1.0
                continue
            for j, t in enumerate(ok_t):
                if mask[j] != 1.0:
                    w.writerow([t, metas[j]["log_name"], "REFUSED_no_labels"] + [""] * 5); nref += 1
                else:
                    w.writerow([t, metas[j]["log_name"], "OK"] + [f"{x:.9g}" for x in labels[j, 0]]); nsc += 1
        f.flush()
        if (i // B) % 5 == 0:
            el = time.time() - t0
            print(f"PROGRESS {i + len(chunk)}/{len(todo)} scored={nsc} refused={nref} {el / max(i + len(chunk), 1):.3f} s/token elapsed={el:.0f}s", flush=True)
    lab.close(); f.close()
    print(f"DONE scored={nsc} refused={nref} wall_s={time.time() - t0:.0f}", flush=True)


def read_csv(p):
    return list(csv.DictReader(open(p)))


def cmd_smoke(a):
    import r10rl_probe_read as R
    d = R.load_dir(a.dump)
    toks = [str(t) for t in d["token"]]
    rows = {r["token"]: r for r in read_csv(os.path.join(a.out, "scores.csv"))}
    diffs, nref, comp = [], 0, 0
    for j, t in enumerate(toks):
        r = rows.get(t)
        if r is None:
            continue
        if r["status"] != "OK":
            nref += 1; continue
        mine = np.array([float(r[k]) for k in TERMS]); ref = d["lab_human"][j].astype(np.float64)
        diffs.append(np.abs(mine - ref).max()); comp += 1
    res = {"n_compared": comp, "n_refused": nref, "max_abs_diff": float(max(diffs)) if diffs else None, "n_exact_0": int(sum(x == 0 for x in diffs))}
    json.dump(res, open(os.path.join(a.out, "smoke.json"), "w"), indent=1); print(res)


def cmd_summarize(a):
    rows = read_csv(os.path.join(a.out, "scores.csv"))
    ok = [r for r in rows if r["status"] == "OK"]
    n_ref = len(rows) - len(ok)
    log = np.array([r["log_name"] for r in ok]); nc = np.array([float(r["nc"]) for r in ok]); dac = np.array([float(r["dac"]) for r in ok])
    both = ((nc == 1.0) & (dac == 1.0)).astype(float)
    human = json.load(open(a.human))
    def tail_class(t):
        k = np.asarray(human[t]); cv = np.abs((k[7] - k[6]) - (k[6] - k[5])).max() < 1e-9
        if not cv: return 0
        return 6 if np.abs((k[6] - k[5]) - (k[5] - k[4])).max() < 1e-9 else 7
    cls = np.array([tail_class(r["token"]) for r in ok])
    def ci(mask):
        L = log[mask]; b = both[mask]; ul, inv = np.unique(L, return_inverse=True)
        s = np.bincount(inv, b); c = np.bincount(inv).astype(float)
        rng = np.random.default_rng(0); out = np.empty(2000)
        for i in range(2000):
            k = rng.integers(0, len(ul), len(ul)); out[i] = s[k].sum() / c[k].sum()
        return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))], len(ul)
    allm = np.ones(len(ok), bool)
    cil, nl = ci(allm)
    res = {"n_scored": len(ok), "n_refused": n_ref, "n_logs": nl, "share_nc1": float((nc == 1).mean()), "share_dac1": float((dac == 1).mean()),
           "share_both": float(both.mean()), "both_ci95_log_cluster_bootstrap_2000_seed0": cil,
           "mean_terms": {k: float(np.mean([float(r[k]) for r in ok])) for k in TERMS}}
    for name, m in (("filled_tail", cls > 0), ("filled_tail_6_real_knots(includes the devkit-gap tokens)", cls == 6), ("filled_tail_7_real_knots", cls == 7), ("not_filled", cls == 0)):
        res[name] = {"n": int(m.sum()), "share_both": float(both[m].mean()) if m.any() else None, "share_nc1": float((nc[m] == 1).mean()) if m.any() else None, "share_dac1": float((dac[m] == 1).mean()) if m.any() else None}
    res["note_devkit_gap"] = "the 244 devkit-gap tokens are a subset of the 6-real-knot group and are not separable from the knot file alone"
    lo, hi = cil
    res["verdict"] = "PASS" if lo >= 0.95 else ("FAIL" if hi < 0.95 else "NO VERDICT")
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1); print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "smoke", "summarize"))
    ap.add_argument("--human", default="/home/nvidia/r8ns/nt/r10rl_in/human/pool_human_knots_91042.json")
    ap.add_argument("--tokens-file", default="/home/nvidia/r8ns/nt/r10rl_in/pool_full/POOL_TOKENS_91042.json")
    ap.add_argument("--tokens-from-human", action="store_true")
    ap.add_argument("--metric-cache", default="/home/nvidia/r8ns/navtrain_full/metric_cache_navtrain")
    ap.add_argument("--pdm-code-dir", default="/home/nvidia/r8ns/nt/r10_code")
    ap.add_argument("--label-python", default="/home/nvidia/r8ns/nt/r10rl_kit/thor_label_py.sh")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--per-log", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "smoke": cmd_smoke, "summarize": cmd_summarize}[a.mode](a)

if __name__ == "__main__":
    main()
