#!/usr/bin/env python3
"""CTRL-LABEL-ID (PREREG_SSPOOL.md section 6, adopted with the drafter's bars by MM ruling R4): the label ROUTE identity on the REAL pool.

The real pool's labels come from the DB route (F:/safehead_cache/code/sh_label.py); SimScale's come from the OpenScene metadata / metric-cache route (ss_label.py).  This control re-labels the real pool tokens whose
OpenScene log is local (the card: 425 tokens, x150, 8 logs, 100 oos) through ss_label.py -- a 12-frame slice [j-3, j+8] of the real log, lidar blanked (shim 1), num_future 8 (shim 2), the horizon patch -- on their
CACHED C1 proposals (props [64,20,3] -> props8 by the bit-exact conversion ss_dump.props8_of) and compares with the cached `tr_*` of index_l2.  Over n_tokens x 64 proposals:
  NC, DAC, DDC, C : |d| <= 1e-6 on >= 99.5 % of the proposals
  EP              : |d| <= 1e-3 on >= 99.5 %        (the DB route's measured deviation is max 4.06e-4, D-REFE-WTRANSP-CACHE-1)
  TTC             : flips REPORTED, not barred here (clause T and section 9 handle TTC)
FAIL = INVALID; the next step is re-labelling the real pool by the metadata route under an amendment.  CPU only, one thread.  A token whose window is not 12 frames long, or whose log is absent, is EXCLUDED and
COUNTED, never dropped silently.  The full 425-token run is the MM's CPU slot (~35 CPU-min); `--limit N` runs a spread of N tokens (a smoke).

    <navsim python> ssp_label_id.py --l2-index index_l2.csv --meta-dir F:/vdactrk_trk_hc40/navsim_logs/trainval --work <scratch> --out report.json [--limit 5]
    (environment: run_label_id.cmd = the route's run_ss_label.cmd: PYTHONPATH=<navsim>;<PK>/refe;<PK>/eval/instruments, NUPLAN_MAPS_ROOT, 1 thread)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import ssp_common as S  # noqa: E402

KEYS = ("nc", "dac", "ddc", "c", "ep")
BARS = {"nc": (1e-6, 0.995), "dac": (1e-6, 0.995), "ddc": (1e-6, 0.995), "c": (1e-6, 0.995), "ep": (1e-3, 0.995)}      # key -> (|d| tolerance, minimum fraction of proposals within it)
POOL_KEY = {k: "tr_" + k for k in KEYS + ("ttc", "pdms")}
CARD_N_TOKENS = 425
CUR = 3                                                                                  # ss_common.CUR (index of the current frame in a 12-frame window)


def judge(new: dict, cached: dict, regress=None) -> dict:
    """PURE.  new / cached = {key: [n_tok, 64] float}.  -> the report fields and `pass`.  `regress` is the deliberate-regression arm: `ep_shift` moves every re-labelled EP by 2e-3 (the EP bar must fail),
    `dac_flip` flips one proposal's DAC (the exact-binary bar must fail when it is more than 0.5 % of the proposals)."""
    n_tok = len(next(iter(new.values())))
    new = {k: np.array(v, np.float64) for k, v in new.items()}
    if regress == "ep_shift":
        new["ep"] = new["ep"] + 2e-3
    if regress == "dac_flip":
        new["dac"] = 1.0 - new["dac"]
    out, ok = {}, True
    for k in KEYS:
        d = np.abs(new[k].astype(np.float32).astype(np.float64) - np.asarray(cached[k], np.float32).astype(np.float64))        # the pool labels are float32: compared after the same cast
        tol, frac = BARS[k]
        f = float((d <= tol).mean())
        out[k] = {"tol": tol, "min_fraction": frac, "fraction_within": f, "n_exceed": int((d > tol).sum()), "worst_abs": float(d.max()), "pass": bool(f >= frac)}
        ok &= out[k]["pass"]
    tn, tc = new["ttc"].astype(np.float32), np.asarray(cached["ttc"], np.float32)
    flips = int((tn != tc).sum())
    out["ttc"] = {"reported_not_barred": True, "n_flip": flips, "fraction_flip": float(flips / tn.size), "n_new1_cached0": int(((tn == 1) & (tc == 0)).sum()), "n_new0_cached1": int(((tn == 0) & (tc == 1)).sum()),
                  "per_token_flips": [int(x) for x in (tn != tc).sum(1)]}
    return {"pass": bool(ok), "n_tokens": int(n_tok), "n_proposals": int(n_tok * 64), "per_key": out, "arm": regress}


def select_population(rows: list, meta_dir, limit: int = 0, tokens=None) -> tuple:
    """-> (selected rows, population report).  Real rows (src != simscale) whose OpenScene log pkl is in `meta_dir`.  `limit` takes an evenly spread subset of the sorted selection."""
    real = [r for r in rows if not S.is_ss(r)]
    have = {r["log"] for r in real if (Path(meta_dir) / f"{r['log']}.pkl").is_file()}
    sel = sorted((r for r in real if r["log"] in have), key=lambda r: (r["log"], r["token"]))
    pop = {"n_real_rows": len(real), "n_logs_with_local_openscene_log": len(have), "n_population": len(sel), "n_oos": int(sum(int(r["oos"]) for r in sel)), "src": sorted({r["src"] for r in sel}),
           "card_expects": CARD_N_TOKENS}
    if tokens:
        sel = [r for r in sel if r["token"] in set(tokens)]
    elif limit and limit < len(sel):
        step = len(sel) / limit
        sel = [sel[int(i * step)] for i in range(limit)]
    pop["n_selected"] = len(sel)
    return sel, pop


def load_cached(rows: list, verify_sha: bool = True) -> tuple:
    """props [n,64,20,3] and the six tracked labels [n,64] of `rows` from the pool's own cache npz files (the same arrays l2_common.Pool reads)."""
    by_file: dict = {}
    for i, r in enumerate(rows):
        by_file.setdefault(r["file"], []).append(i)
    props = np.zeros((len(rows), 64, 20, 3), np.float32)
    lab = {k: np.zeros((len(rows), 64), np.float32) for k in KEYS + ("ttc", "pdms")}
    for f, idxs in by_file.items():
        if verify_sha and S.sha256_file(f) != rows[idxs[0]]["sha256"]:
            raise SystemExit(f"REFUSED: {f}: sha256 differs from the sealed index (the cache changed after sealing)")
        z = np.load(f, allow_pickle=False)
        tk = {str(t): j for j, t in enumerate(z["token"].astype(str))}
        sel = np.array([tk[rows[i]["token"]] for i in idxs])
        ii = np.array(idxs)
        props[ii] = z["props"][sel]
        for k in lab:
            lab[k][ii] = z[POOL_KEY[k]][sel]
    return props, lab


def real_window(log_frames: list, token: str):
    j = next((i for i, f in enumerate(log_frames) if f["token"] == token), None)
    if j is None or j < CUR or j + 8 >= len(log_frames):
        return None
    return log_frames[j - CUR:j + 9]


def route_labeller(route_dir, work: Path, extend: str = "cv"):
    """-> (labeller(window, props8) -> ({key: [64] float} | None, info), props8_of, load_openscene_log).  Imports ss_label (NAVSIM) lazily: only the real run needs the NAVSIM environment."""
    sys.path.insert(0, str(route_dir))
    import ss_dump
    import ss_label
    ss_label.EXTEND = extend

    def labeller(window, props8):
        return ss_label.label_window(work, window, props8)
    return labeller, ss_dump.props8_of


def load_openscene_log(meta_dir, log: str, route_dir):
    sys.path.insert(0, str(route_dir))
    import io
    import ss_common
    return ss_common.SafeUnpickler(io.BytesIO(open(Path(meta_dir) / f"{log}.pkl", "rb").read())).load()


def run_identity(rows: list, meta_dir, work: Path, route_dir, *, limit: int = 0, tokens=None, labeller=None, props8_fn=None, log_loader=None, regress=None, verify_sha: bool = True) -> dict:
    """The control.  `labeller`, `props8_fn`, `log_loader` are injectable (tests); by default the real route."""
    sel, pop = select_population(rows, meta_dir, limit, tokens)
    if labeller is None:
        labeller, props8_fn = route_labeller(route_dir, Path(work))
    log_loader = log_loader or (lambda lg: load_openscene_log(meta_dir, lg, route_dir))
    props, cached = load_cached(sel, verify_sha)
    new = {k: [] for k in KEYS + ("ttc",)}
    keep, excluded, times, cache = [], [], [], {}
    for i, r in enumerate(sel):
        lg = r["log"]
        if lg not in cache:
            cache[lg] = log_loader(lg)
        w = real_window(cache[lg], r["token"])
        if w is None:
            excluded.append({"token": r["token"], "why": "no 12-frame window [j-3, j+8] in the real log"})
            continue
        t0 = time.time()
        lab, info = labeller(w, props8_fn(props[i]))
        times.append(time.time() - t0)
        if lab is None:
            excluded.append({"token": r["token"], "why": str(info.get("error", "label failed"))[:200]})
            continue
        keep.append(i)
        for k in new:
            new[k].append(np.asarray(lab[k], np.float64))
    rep = {"population": pop, "n_excluded": len(excluded), "excluded": excluded[:20], "seconds_per_token_mean": float(np.mean(times)) if times else None}
    if not keep:
        rep.update({"pass": False, "n_tokens": 0, "n_proposals": 0, "reason": "no token could be re-labelled"})
        return rep
    ki = np.array(keep)
    rep.update(judge({k: np.stack(v) for k, v in new.items()}, {k: cached[k][ki] for k in KEYS + ("ttc",)}, regress))
    rep["tokens"] = [sel[i]["token"] for i in keep]
    rep["full_card_population"] = bool(len(keep) == CARD_N_TOKENS)
    rep["evidence"] = "MEASURED (this run)" + ("" if rep["full_card_population"] else f" -- {len(keep)} of the card's {CARD_N_TOKENS} tokens: a SMOKE, not the control")
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l2-index", required=True)
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--route-dir", default=os.environ.get("SSP_ROUTE_DIR", str(HERE.parent / "route")))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tokens", default=None, help="comma list: only these tokens")
    ap.add_argument("--regress", default=None, choices=("ep_shift", "dac_flip"), help="deliberate-regression arm: the control must FAIL")
    a = ap.parse_args(argv)
    rows = S.read_index(a.l2_index)
    S.assert_real_only(rows, "ssp_label_id.py (--l2-index is Level 2's real index)")
    Path(a.work).mkdir(parents=True, exist_ok=True)
    rep = run_identity(rows, a.meta_dir, Path(a.work), a.route_dir, limit=a.limit, tokens=a.tokens.split(",") if a.tokens else None, regress=a.regress)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print("ZZSSP_LABEL_ID", "PASS" if rep["pass"] else "FAIL", "tokens", rep.get("n_tokens"), "proposals", rep.get("n_proposals"), "excluded", rep.get("n_excluded"))
    return 0 if rep["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
