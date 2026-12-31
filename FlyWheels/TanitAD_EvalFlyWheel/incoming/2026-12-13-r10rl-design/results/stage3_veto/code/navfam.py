"""navfam.py -- the four metric families of ONE navtest pair (arm minus A1X-C), CPU only, from the seams the scorer reads.  MM 4a3d05, 2026-12-23.

Nothing is re-derived: the cells are `stack/scripts/r10rl_read.py:families` (the stage-2 reader's own: LONGITUDINAL target speed + distance keeping, LATERAL, TACTICAL, STRATEGIC),
its estimator (paired log-cluster bootstrap, B 2000, seed 0), and the per-token inputs are `tanitad/eval/r10rl_families.py:dump_inputs` (driving command, logged human future,
ego speed, lead-agent tracks from the token's NAVSIM metric_cache.pkl).  The ONLY new thing is the plumbing: the pick's plan comes from the seam's `poses[:, :, :2]` (what the
NAVSIM scorer reads) in place of the probe's `feat_plan`.

  navfam.py --tree T inputs   --inputs navtest_inputs.json.gz --cache ROOT --out DIR [--procs 6]     -> DIR/nav_inputs.npz
  navfam.py --tree T dumps    --nav DIR --seam S.npz --name base_s0 --inputs ...                      -> DIR/dumps/<name>/part_0000.npz (the frame check's input too)
  navfam.py --tree T families --base DIR/dumps/base_s0 --rl DIR/dumps/rl_s0 --out F.json
Tier: T1-family, NAVSIM v1.1 non-reactive open loop.  Report-only (no clause of the card reads a family cell).
"""
import argparse
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool

ap = argparse.ArgumentParser()
ap.add_argument("--tree", required=True)
ap.add_argument("cmd", choices=["inputs", "dumps", "frame", "families"])
for k in ("inputs", "cache", "out", "nav", "seam", "name", "base", "rl"):
    ap.add_argument("--" + k, default="")
ap.add_argument("--procs", type=int, default=6)
a = ap.parse_args()
for p in (os.path.join(a.tree, "stack"), os.path.join(a.tree, "stack", "scripts"), os.path.join(a.tree, "taniteval")):
    sys.path.insert(0, p)
import numpy as np  # noqa: E402

from tanitad.eval import r10rl_families as RF  # noqa: E402

_fc = RF._U.find_class


def _find_class(self, module, name):      # the navtest cache was built on Windows: its `file_path` pickles as pathlib.WindowsPath, which Linux cannot instantiate; the field is never read
    if name in ("WindowsPath", "PosixPath") and module.startswith("pathlib"):
        import pathlib
        return pathlib.PureWindowsPath if name == "WindowsPath" else pathlib.PurePosixPath
    return _fc(self, module, name)


RF._U.find_class = _find_class
DOC, IDX = None, None


def one(tok):
    return tok, RF.dump_inputs(tok, DOC, IDX[tok])


def index(root):
    out = {}
    for lg in os.scandir(root):
        if not lg.is_dir():
            continue
        for st in os.scandir(lg.path):
            if st.is_dir():
                for tk in os.scandir(st.path):
                    p = os.path.join(tk.path, "metric_cache.pkl")
                    if os.path.isfile(p):
                        out[tk.name] = (lg.name, p)
    return out


def load_doc(p):
    return json.load(gzip.open(p, "rt", encoding="utf-8"))["tokens"]


if a.cmd == "inputs":
    DOC = load_doc(a.inputs)
    ix = index(a.cache)
    toks = sorted(DOC)
    miss = [t for t in toks if t not in ix]
    assert not miss, f"{len(miss)} tokens without a metric cache"
    bad = [t for t in toks if DOC[t]["log_name"] != ix[t][0]]
    assert not bad, f"{len(bad)} tokens whose cache log differs from the inputs' log"
    IDX = {t: ix[t][1] for t in toks}
    t0 = time.time()
    cols, order = {}, []
    with Pool(a.procs) as pool:
        for i, (t, r) in enumerate(pool.imap(one, toks, chunksize=32)):
            order.append(t)
            for k, v in r.items():
                cols.setdefault(k, []).append(v)
            if i % 1000 == 0:
                print(i, round(time.time() - t0, 1), flush=True)
    assert order == toks
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "nav_inputs.npz"), token=np.array(toks), log_name=np.array([DOC[t]["log_name"] for t in toks]), **{k: np.stack(v) for k, v in cols.items()})
    ln = np.array(cols["lead_n"])
    print("ZZNAVFAM_INPUTS_OK n", len(toks), "cache_read", int((ln >= 0).sum()), "future", int(np.array(cols["gt_future_present"]).sum()), "truncated", int(np.array(cols["lead_truncated"]).sum()))
elif a.cmd == "dumps":
    z = np.load(os.path.join(a.nav, "nav_inputs.npz"), allow_pickle=False)
    s = np.load(a.seam, allow_pickle=False)
    st = [str(t) for t in s["token"]]
    pos = {t: i for i, t in enumerate(st)}
    toks = [str(t) for t in z["token"]]
    assert len(pos) == len(st) == len(toks) and set(st) == set(toks), "token sets differ"
    man = json.load(open(a.seam.replace(".npz", ".manifest.json"), encoding="utf-8"))      # stand-in rows are counted in the manifest (the seam's `source` reads "precomputed" on every row)
    assert man.get("n_cv_standin_rows") == 0 and man.get("n_missing") == 0 and man.get("partial") is False and man.get("n_rows") == len(toks), "the seam holds stand-in or missing rows"
    o = np.array([pos[t] for t in toks])
    poses, knots = s["poses"][o].astype(np.float64), s["knots"][o].astype(np.float64)
    assert poses.shape[1:] == (8, 3) and np.isfinite(poses).all()
    d = os.path.join(a.nav, "dumps", a.name)
    assert not os.path.exists(d), d + " exists"
    os.makedirs(d)
    np.savez_compressed(os.path.join(d, "part_0000.npz"), feat_plan=poses[:, :, :2].reshape(len(toks), 16).astype(np.float32),
                        plan_times_s=np.tile(np.arange(1, 9) * 0.5, (len(toks), 1)), **{k: z[k] for k in z.files})      # these plans ARE on the 0.5 s grid (D-R10RL-PLANGRID-1)
    print("ZZNAVFAM_DUMP_OK", a.name, len(toks), "max |poses_xy - knots| m", float(np.abs(poses[:, :, :2] - knots).max()))
elif a.cmd == "frame":                    # the committed frame check (r10rl_famext_frame.py), under the same one-line unpickler patch
    import r10rl_famext_frame as FR
    sys.exit(FR.main(["check", "--dump", a.base, "--metric-cache", a.cache, "--n", "200", "--tol-m", "0.10", "--logs-root", a.inputs, "--out", a.out]))
else:
    import r10rl_probe_read as RD
    import r10rl_read as RR
    b, r = RD.load_dir(a.base), RD.load_dir(a.rl)
    assert [str(t) for t in b["token"]] == [str(t) for t in r["token"]] and len(b["token"]) == 12146
    te = os.path.join(a.tree, "taniteval")
    fam = RR.families(b, r, [str(c) for c in b["log_name"]], 2000, te)
    selfz = RR.families(b, b, [str(c) for c in b["log_name"]], 200, te)
    zero = max([abs(m["delta"]) for f in ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC") for m in selfz[f].get("metrics", {}).values() if m.get("status") == "OK"]
               + [abs(m["delta"]) for c in selfz["LONGITUDINAL"]["distance_keeping"].get("slices", {}).values() for m in c["metrics"].values() if m.get("status") == "OK"])
    out = {"schema": "navfam/1", "base": a.base, "rl": a.rl, "tier": RF.TIER, "estimator": RF.ESTIMATOR, "control_self_pair_max_abs_delta": zero, "families": fam}
    assert zero == 0.0, f"self pair reads {zero}"
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else list(o))
    print("ZZNAVFAM_FAMILIES_OK", {f: v.get("status") for f, v in fam.items()}, "dk", fam["LONGITUDINAL"]["distance_keeping"].get("status"))
