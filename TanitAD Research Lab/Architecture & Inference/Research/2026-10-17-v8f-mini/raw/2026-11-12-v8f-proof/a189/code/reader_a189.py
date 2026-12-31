"""reader_a189.py -- card ADD189 sections 3 to 5 (does the lead distance reach the world-model state?). T0 diagnostic, CPU only, no training.

  python -I reader_a189.py --extract CTLr_s0            # states of one model on the E0 eval cache -> out/STATES_<arm>.npz   (INT arms: --extract INT_s0 --tokens-dir <E1 token folder>)
  python -I reader_a189.py --read-ctlr                  # reader output for CTLr s0, s1 -> out/REAL_CTLR_A189.json   (no contrast, no name: needs INT)
  python -I reader_a189.py --read-int --tokens-dir D    # NOT run before the E1 tokens exist: contrast INT - CTLr per base, controls, name -> out/RESULT_A189.json

Quantity: dR2 = R2(state + ego) - R2(ego) of the lead gap (0 to 60 m, lead present), out of fold by clip (five folds, ridge, as ADD155 wua_a1), ego = speed, acceleration, yaw rate over the
11 frames up to t. Stages: TOK (adapter tokens, mean over the 40 tokens of a frame), L1, L2, L3. Contrast INT - CTLr per base with ONE paired clip-cluster bootstrap (B 2,000)."""
import argparse, hashlib, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
WUA = os.environ.get("A189_WUA", "F:/TanitAD-scratch/v8proof/wua")
TREE = os.environ.get("A189_TREE", "F:/TanitAD-scratch/v8proof/a185/b2port/tree_a184/stack")
for p in (WUA, TREE):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np
import wua_a1 as A1

E0_CACHE = os.environ.get("A189_E0_CACHE", "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval")
EXPORTS = os.environ.get("A189_EXPORTS", "C:/Users/Admin/v8proof_reads_a176/exports")
OUT = os.environ.get("A189_OUT", HERE.rsplit("/", 1)[0] + "/out")
BANKED_SHA = {"INT_s0": "adf9543df93c9629bedf89f99d1104593ee946d5cbaa65d9a0b26ac3ab573111", "CTLr_s0": "9db0026b45e6d1afd2d20f31784ba6fb33d3c12846a742d0233f526860000e75",
              "INT_s1": "9cc109ff3d14b09b4d46f88ce5690bf1eb16ae95aa400dfd009c0e4bdab42d35", "CTLr_s1": "dae22d0f2eb20e3dd7b5ecabd4014b6a5e2c62e36a4ae32982a45efef992c83b"}
STAGES = ("TOK", "L1", "L2", "L3")
NAMES = ("LEADSTATE-INVALID", "LEADSTATE-REACHES", "LEADSTATE-STOPS-AT-L1", "LEADSTATE-STOPS-AT-TOKENS", "LEADSTATE-ABSENT")
GAP_LO, GAP_HI, FAR_LO = 0.0, 60.0, 30.0
H_EGO = A1.H
PERM_ABS = 0.02
PRIMARY = "far"          # AM1: the names read the 30 to 60 m contrast; 0 to 60 m ("main") is beside
JOINT = (("L1", 1, 10), ("L2", 2, 10), ("L3", 3, 12))          # level, rollout level key, frames per pair (gapread2.py)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def clip_list(cache=E0_CACHE):
    return sorted(json.loads(l)["clip"] for l in open(f"{cache}/manifest.jsonl", encoding="utf-8") if l.strip())


def labels():
    Lb = np.load(A1.LAB, allow_pickle=True)
    names = [str(n) for n in Lb["names"]]
    return Lb, names


# ------------------------------------------------------------------------------------------------ model and states
def load_model(arm):
    import torch
    from tanitad.models import v8f_mini as M
    assert "tree_a184" in M.__file__ or os.environ.get("A189_TREE"), M.__file__
    p = f"{EXPORTS}/{arm}/ckpt_cfgstripped.pt"
    got = sha256_file(p)
    if got != BANKED_SHA[arm]:
        raise RuntimeError(f"{arm} checkpoint sha {got} != banked {BANKED_SHA[arm]}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = M.V8FMini(M.V8FMiniConfig(**ck["cfg"]), M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    m.load_state_dict(ck["model"], strict=True)
    return m.eval(), got


def extract_states(arm, tokens_dir=None, limit=0, a3=True):
    """States of one model on one token set. tokens_dir None = the E0 eval cache (full clip dicts); else a folder of <clip>.pt holding {'pool4x10'} (the ADD189 re-encode).
    Ego channels always come from the E0 cache (the same frames). Returns a dict of arrays; A3 anchor rollouts (L2 k5 / k15, logged actions) when a3."""
    import torch
    import wua_extract as WX
    torch.set_num_threads(int(os.environ.get("A189_THREADS", "6")))
    m, sha = load_model(arm)
    clips = clip_list()[:limit] if limit else clip_list()
    TM, Z, CI, TT, V, A, YR, AC, AT, R5, R15 = [], {1: [], 2: [], 3: []}, [], [], [], [], [], [], [], [], []
    WX.OFFS = {"base": (0.0, 0.0)}
    t0 = time.time()
    with torch.no_grad():
        for j, c in enumerate(clips):
            d = torch.load(f"{E0_CACHE}/clips/{c}.pt", map_location="cpu", weights_only=False)
            if tokens_dir is None:
                x = d["pool4x10"].float()[None]
            else:
                e = torch.load(f"{tokens_dir}/{c}.pt", map_location="cpu", weights_only=False)
                x = e["pool4x10"].float()[None]
                if tuple(x.shape[1:]) != tuple(d["pool4x10"].shape):
                    raise RuntimeError(f"{c}: token shape {tuple(x.shape)} vs E0 {tuple(d['pool4x10'].shape)}")
            adapt = m._encode({"feats": x})[0]
            T = adapt.shape[0]
            z1 = m.wm.z1(adapt[None])[0]; z2 = m.wm.stack.encoders[0](z1); z3 = m.wm.stack.encoders[1](z2)
            TM.append(adapt.mean(1).float().numpy())
            for lv, z in ((1, z1), (2, z2), (3, z3)):
                Z[lv].append(z.float().numpy())
            CI.append(np.full(T, j, np.int32)); TT.append(np.arange(T, dtype=np.int16))
            V.append(d["v"].float().numpy()); A.append(d["a"].float().numpy()); YR.append(d["yaw_rate"].float().numpy())
            if a3:
                act_raw = torch.stack([d["a"].float(), d["yaw_rate"].float()], -1)
                for t in range(WX.ANCHOR0, T - 5, WX.ANCHOR_STEP):
                    ro = WX.rollouts(m.wm, z1, act_raw, t)
                    for k, lst in ((5, R5), (15, R15)):
                        v_ = ro.get(("base", 2, k))
                        lst.append(v_ if v_ is not None else np.full(z1.shape[1], np.nan, np.float32))
                    AC.append(j); AT.append(t)
            if (j + 1) % 35 == 0:
                print(f"[a189 {arm}] {j + 1}/{len(clips)} {time.time() - t0:.0f}s", flush=True)
    out = {"TOK": np.concatenate(TM), "L1": np.concatenate(Z[1]), "L2": np.concatenate(Z[2]), "L3": np.concatenate(Z[3]), "clip_idx": np.concatenate(CI), "t": np.concatenate(TT),
           "v": np.concatenate(V), "a": np.concatenate(A), "yaw_rate": np.concatenate(YR), "clips": np.array(clips)}
    if a3:
        out.update({"anc_clip": np.array(AC, np.int32), "anc_t": np.array(AT, np.int16), "R2_k5": np.stack(R5).astype(np.float32), "R2_k15": np.stack(R15).astype(np.float32)})
    out["ckpt_sha256"] = np.array(sha)
    return out


# ------------------------------------------------------------------------------------------------ the reader
def ego_history(v, a, yr, ci, t):
    """[N, 33] speed, acceleration, yaw rate for frames t-10..t of the SAME clip; NaN where t < 10 (ADD155 wua_a1)."""
    N = len(ci)
    e = np.full((N, 3 * (H_EGO + 1)), np.nan)
    for i in np.where(t >= H_EGO)[0]:
        sl = slice(i - H_EGO, i + 1)
        assert ci[i - H_EGO] == ci[i]
        e[i] = np.concatenate([v[sl], a[sl], yr[sl]])
    return e


class Frame:
    """Everything a read needs that does not depend on the model: clips, folds, ego history, labels, bootstrap weights."""

    def __init__(self, st, limit_labels=True):
        Lb, names = labels()
        n = len(st["clip_idx"])
        assert (st["clip_idx"] == Lb["clip_idx"][:n]).all() and (st["t"].astype(int) == Lb["t"][:n].astype(int)).all(), "states and labels misaligned"
        self.ci = st["clip_idx"].astype(int); self.t = st["t"].astype(int); self.clips = [str(c) for c in st["clips"]]
        self.nc = len(self.clips); self.fclip = A1.fold_of(self.clips); self.fo = self.fclip[self.ci]
        self.ego = ego_history(st["v"].astype(np.float64), st["a"].astype(np.float64), st["yaw_rate"].astype(np.float64), self.ci, self.t)
        Y = Lb["Y"][:n]
        self.gap = Y[:, names.index("lead_gap")].astype(np.float64); self.closing = Y[:, names.index("lead_closing")].astype(np.float64)
        self.W = A1.boot_w(self.nc)

    def mask(self, kind):
        ok = np.isfinite(self.ego).all(1) & np.isfinite(self.gap)
        if kind == "main":
            return ok & (self.gap >= GAP_LO) & (self.gap <= GAP_HI)
        if kind == "far":
            return ok & (self.gap >= FAR_LO) & (self.gap <= GAP_HI)
        if kind == "closing":
            return ok & (self.gap >= GAP_LO) & (self.gap <= GAP_HI) & np.isfinite(self.closing)
        raise KeyError(kind)

    def permuted_gap(self, seed=7):
        """Clip-permuted labels: row (c, t) gets the label of (perm[c], t); NaN where that frame does not exist (as ADD155 control c1)."""
        rng = np.random.default_rng(seed)
        perm = np.arange(self.nc)
        while (perm == np.arange(self.nc)).any():
            perm = rng.permutation(self.nc)
        look = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(self.ci, self.t))}
        src = np.array([look.get((int(perm[c]), int(t)), -1) for c, t in zip(self.ci, self.t)])
        g = np.full(self.gap.shape, np.nan); ok = src >= 0; g[ok] = self.gap[src[ok]]
        return g


def clip_stats(y, pf, pe, ci, nc):
    S = lambda v: np.bincount(ci, weights=v, minlength=nc)
    return {"n": S(np.ones(len(y))), "sy": S(y), "syy": S(y ** 2), "sf": S((y - pf) ** 2), "se": S((y - pe) ** 2)}


def _sst(s, w):
    return (w @ s["syy"]) - (w @ s["sy"]) ** 2 / (w @ s["n"])


def dr2(s, W):
    one = np.ones(len(s["n"]))
    sst0 = _sst(s, one); sstb = np.array([_sst(s, w) for w in W])
    d0 = (s["se"].sum() - s["sf"].sum()) / sst0
    db = (W @ s["se"] - W @ s["sf"]) / sstb
    return {"r2_state_ego": float(1 - s["sf"].sum() / sst0), "r2_ego": float(1 - s["se"].sum() / sst0), "dr2": float(d0), "ci": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]}


def contrast(sa, sb, W):
    """dR2(a) - dR2(b), the SAME rows, ONE bootstrap draw per resample (paired by clip)."""
    one = np.ones(len(sa["n"]))
    assert np.allclose(sa["syy"], sb["syy"]) and np.allclose(sa["se"], sb["se"]), "paired contrast needs identical rows and ego reader"
    d0 = (sb["sf"].sum() - sa["sf"].sum()) / _sst(sa, one)
    sst = np.array([_sst(sa, w) for w in W]); db = (W @ sb["sf"] - W @ sa["sf"]) / sst
    return {"contrast": float(d0), "ci": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]}


def read_state(fr, X, y, m):
    """OOF ridge of y on [X, ego] and on [ego] only, rows m. -> clip statistics (state+ego and ego-only share y and rows)."""
    ci, fo = fr.ci[m], fr.fo[m]
    Xf = np.concatenate([X[m], fr.ego[m]], 1)
    pf = A1.oof_ridge(Xf, y[m], ci, fo)
    pe = A1.oof_ridge(fr.ego[m], y[m], ci, fo)
    ok = np.isfinite(pf) & np.isfinite(pe)
    return clip_stats(y[m][ok], pf[ok], pe[ok], ci[ok], fr.nc), int(ok.sum())


def read_all(fr, states, with_perm=True):
    """states {stage: [N, D]} -> {cell: clip statistics}. Cells: main|far|closing per stage; perm|<stage> (clip-permuted gap labels)."""
    out, n = {}, {}
    gp = fr.permuted_gap() if with_perm else None
    for sname in STAGES:
        X = states[sname].astype(np.float64)
        for kind, y in (("main", fr.gap), ("far", fr.gap), ("closing", fr.closing)):
            out[f"{kind}|{sname}"], n[f"{kind}|{sname}"] = read_state(fr, X, y, fr.mask(kind))
        if with_perm:
            mp = np.isfinite(fr.ego).all(1) & np.isfinite(gp) & (gp >= GAP_LO) & (gp <= GAP_HI)
            out[f"perm|{sname}"], n[f"perm|{sname}"] = read_state(fr, X, gp, mp)
    return out, n


def summarize(cells, n, W):
    return {k: dict(dr2(v, W), n=n[k]) for k, v in cells.items()}


# ------------------------------------------------------------------------------------------------ the names (card section 4, first matching)
def name_of(controls_ok, lb):
    """lb: {stage: {base: lower bound of the dR2 contrast}}. Returns one of NAMES. Order is the card's."""
    if not controls_ok:
        return NAMES[0]
    pos = lambda s: all(lb[s][b] > 0 for b in lb[s])
    if pos("L2"):
        return NAMES[1]
    if pos("L1"):
        return NAMES[2]
    if pos("TOK"):
        return NAMES[3]
    return NAMES[4]


def controls_ok(perm_dr2, raw_lb_far, ckpt_ok, e0_cache_ok, perm_contrast_lb=()):
    """AM1 (one-sided: a leak reads positive). perm_dr2: every clip-permuted dR2 (<= +0.02); perm_contrast_lb: lower bounds of the permuted INT - CTLr contrasts (none above 0); raw_lb_far: lower bound of E1 raw tokens minus E0 raw tokens at 30 to 60 m (> 0)."""
    return bool(all(x <= PERM_ABS for x in perm_dr2) and all(x <= 0 for x in perm_contrast_lb) and raw_lb_far > 0 and ckpt_ok and e0_cache_ok)


def contrast_block(fr, st_int, st_ctl, sint, sctl):
    """sint / sctl: read_all outputs for the paired models of ONE base. Returns {cell: contrast+ci}."""
    return {k: contrast(sint[k], sctl[k], fr.W) for k in sctl if not k.startswith("perm|")}


# ------------------------------------------------------------------------------------------------ raw-token control (E1 raw tokens read the distance above E0's)
def raw_token_stats(fr, tokens_dir, clips):
    """Frame mean of pool4x10 (1024 dims) from a folder of clip files -> far (30 to 60 m) clip statistics."""
    import torch
    X = []
    for c in clips:
        p = f"{tokens_dir}/{c}.pt"
        X.append(torch.load(p, map_location="cpu", weights_only=False)["pool4x10"].float().mean(1).numpy())
    X = np.concatenate(X).astype(np.float64)
    s, n = read_state(fr, X, fr.gap, fr.mask("far"))
    return s, n


# ------------------------------------------------------------------------------------------------ A3 skill of the imagined L2 state (lead gap), as wua_imag
def a3_skill(fr, st):
    import wua_imag as WI
    key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(fr.ci, fr.t))}
    Z = st["L2"].astype(np.float64); y = fr.gap; ok = np.isfinite(y)
    P = WI.fold_models(Z[ok], y[ok][:, None], fr.ci[ok], fr.fo[ok])
    ac, at = st["anc_clip"].astype(int), st["anc_t"].astype(int); af = fr.fclip[ac]
    i0 = np.array([key[(c, t)] for c, t in zip(ac, at)])

    def pred(X, f):
        o = np.full(len(X), np.nan)
        for k in range(5):
            s = (f == k) & np.isfinite(X).all(1)
            if s.any():
                o[s] = WI.apply(P, k, X[s])[:, 0]
        return o
    out = {}
    for k in (5, 15):
        h = 2 * k
        Zr = st[f"R2_k{k}"].astype(np.float64)
        fut = np.array([key.get((c, t + h), -1) for c, t in zip(ac, at)])
        sel = (fut >= 0) & np.isfinite(Zr).all(1)
        yt = np.full(len(ac), np.nan); yt[sel] = y[fut[sel]]
        sel &= np.isfinite(yt)
        pi, pc, po = pred(Zr[sel], af[sel]), pred(Z[i0[sel]], af[sel]), pred(Z[fut[sel]], af[sel])
        yy, cc = yt[sel], ac[sel]
        g = np.isfinite(pi) & np.isfinite(pc) & np.isfinite(po)
        pi, pc, po, yy, cc = pi[g], pc[g], po[g], yy[g], cc[g]
        S = lambda v: np.bincount(cc, weights=v, minlength=fr.nc)
        si, sc, so, n = S((yy - pi) ** 2), S((yy - pc) ** 2), S((yy - po) ** 2), S(np.ones(len(cc)))
        d = (fr.W @ sc - fr.W @ si) / (fr.W @ n)
        out[f"L2|k{k}|lead_gap"] = {"h_s": h * 0.2, "n": int(len(cc)), "n_clips": int(len(np.unique(cc))), "mse_imag": float(si.sum() / n.sum()), "mse_copy": float(sc.sum() / n.sum()),
                                    "skill": float(1 - si.sum() / sc.sum()), "copy_minus_imag": float((sc.sum() - si.sum()) / n.sum()), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


# ------------------------------------------------------------------------------------------------ the joint change reader and its known-answer test (gapread2.py)
def _ridge(X, Y, lam):
    mu = X.mean(0); sd = X.std(0) + 1e-6; A = (X - mu) / sd; ym = Y.mean(0)
    w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (Y - ym))
    return w / sd[:, None]


def joint_known_answer(fr, st, lam=0.1, B=1000):
    """Reads the 2 s state change dz into (d gap, d speed), out of fold by clip (six folds as gapread2). Known answer: the gain of one half of the clips inverts the gain of the other
    (want identity). Returns per level r2 of the change reader, the mean known-answer matrix (rows: true gap, speed; columns: read gap, speed) and its bootstrap interval."""
    v = st["v"].astype(np.float64); gap = fr.gap; ci, t = fr.ci, fr.t
    rng = np.random.default_rng(2); fold = rng.permutation(fr.nc) % 6
    out = {}
    for lev, _, H in JOINT:
        Z = st[lev].astype(np.float64)
        i = np.where((ci[:-H] == ci[H:]) & (t[H:] - t[:-H] == H))[0]
        g = np.stack([gap[i + k] for k in range(H + 1)], 1)
        i = i[np.isfinite(g).all(1) & (np.abs(np.diff(g, axis=1)) < 3).all(1)]
        Y = np.stack([gap[i + H] - gap[i], v[i + H] - v[i]], 1); X = Z[i + H] - Z[i]; c = ci[i]; f = fold[c]
        Wk = {k: _ridge(X[f != k], Y[f != k], lam) for k in range(6)}; P = np.zeros_like(Y)
        for k in range(6):
            P[f == k] = X[f == k] @ Wk[k]
        cl = np.unique(c); XX = np.array([Y[c == q].T @ Y[c == q] for q in cl]); XP = np.array([Y[c == q].T @ P[c == q] for q in cl]); half = fold[cl] % 2

        def gain(wt, h=None):
            mm = wt if h is None else wt * (half == h)
            return np.linalg.solve(np.tensordot(mm, XX, 1), np.tensordot(mm, XP, 1))

        def known(wt):
            return [gain(wt, 1 - h) @ np.linalg.inv(gain(wt, h)) for h in (0, 1)]
        K = np.mean(known(np.ones(len(cl))), 0); ks = []
        for _ in range(B):
            wt = np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl)).astype(float)
            try:
                ks.append(np.mean(known(wt), 0))
            except np.linalg.LinAlgError:
                pass
        kq = np.percentile(ks, [2.5, 97.5], axis=0); r2 = 1 - ((P - Y) ** 2).sum(0) / (Y ** 2).sum(0)
        out[lev] = {"pairs": int(len(i)), "clips": int(len(cl)), "lam": lam, "r2_dgap_dspeed": [float(x) for x in r2], "known_answer_mean": K.round(3).tolist(),
                    "known_gap_gap": [float(K[0, 0]), float(kq[0, 0, 0]), float(kq[1, 0, 0])], "known_speed_into_gap": [float(K[1, 0]), float(kq[0, 1, 0]), float(kq[1, 1, 0])],
                    "known_speed_speed": [float(K[1, 1]), float(kq[0, 1, 1]), float(kq[1, 1, 1])], "known_answer_pass": bool(abs(K[0, 0] - 1) < 0.3 and abs(K[1, 0]) < 0.3 and kq[0, 0, 0] > 0.5)}
    return out


# ------------------------------------------------------------------------------------------------ planted world
def plant(st, stage, fr, snr=0.7, seed=5):
    """A copy of the states in which the lead gap (standardised; 0 where there is no lead) is written into ONE stage: Z + snr * std(Z) * sign vector * z(gap). Other stages are left as they are."""
    o = dict(st)
    g = np.where(np.isfinite(fr.gap), fr.gap, np.nan)
    gz = np.where(np.isfinite(g), (g - np.nanmean(g)) / np.nanstd(g), 0.0)
    Z = st[stage].astype(np.float64)
    sg = np.random.default_rng(seed).choice([-1.0, 1.0], size=Z.shape[1])
    o[stage] = (Z + snr * Z.std(0) * sg * gz[:, None]).astype(np.float32)
    return o


def stage_states(st):
    return {s: st[s] for s in STAGES}


def lower_bounds_vs(fr, st_int_by_base, st_ctl_by_base, kind="main"):
    """{stage: {base: lower bound of the dR2 contrast}} for a set of bases, reading each stage of each pair."""
    lb = {}
    for sname in STAGES:
        lb[sname] = {}
        for b in st_ctl_by_base:
            si, _ = read_state(fr, st_int_by_base[b][sname].astype(np.float64), fr.gap, fr.mask(kind))
            sc, _ = read_state(fr, st_ctl_by_base[b][sname].astype(np.float64), fr.gap, fr.mask(kind))
            lb[sname][b] = contrast(si, sc, fr.W)["ci"][0]
    return lb


# ------------------------------------------------------------------------------------------------ CLI
def save_states(st, path):
    np.savez(path, **st)


def load_states(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


WIDE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5, 1e6)


def set_alphas(wide):
    """Card form = ADD155's grid (0.1 .. 1000). --wide-alpha extends it to 1e6: build-time probe on CTLr_s0 read the clip-permuted control at -0.33 / -0.22 / -0.17 / -0.16 (TOK, L1, L2, L3) on the card grid
    and -0.05 / -0.04 / -0.01 / -0.02 on the wide grid, real dR2 unchanged to within 0.03. The default stays the card's form."""
    A1.ALPHAS = WIDE_ALPHAS if wide else (0.1, 1.0, 10.0, 100.0, 1000.0)


def cmd_read_ctlr(tag=""):
    res = {"alphas": list(A1.ALPHAS), "card": "ADD189", "object": "CTLr reader output (E0 tokens). No INT number, no contrast, no name: the E1 tokens do not exist yet.", "tier": "T0 (logged frames, teacher-forced states), diagnostic only, never driving performance",
           "estimator": "episode-cluster bootstrap over 141 eval clips (B 2000), out-of-fold ridge by clip (5 folds); the clip-permuted control reads the false-positive floor", "bases": {}}
    for arm in ("CTLr_s0", "CTLr_s1"):
        sp = f"{OUT}/STATES_{arm}.npz"
        st = load_states(sp)
        fr = Frame(st)
        cells, n = read_all(fr, stage_states(st))
        summ = summarize(cells, n, fr.W)
        res["bases"][arm] = {"ckpt_sha256": str(st["ckpt_sha256"]), "ckpt_sha_matches_banked": str(st["ckpt_sha256"]) == BANKED_SHA[arm], "dr2": summ,
                             "a3_lead_gap_skill": a3_skill(fr, st), "joint_change_reader_known_answer": joint_known_answer(fr, st),
                             "permuted_within_abs_bar_0.02": bool(all(abs(summ[f"perm|{s}"]["dr2"]) <= PERM_ABS for s in STAGES)),
                             "permuted_no_positive_leak_le_0.02": bool(all(summ[f"perm|{s}"]["dr2"] <= PERM_ABS for s in STAGES))}
        print(arm, {s: round(summ[f"main|{s}"]["dr2"], 4) for s in STAGES}, flush=True)
    res["e0_cache"] = e0_cache_id()
    json.dump(res, open(f"{OUT}/REAL_CTLR_A189{tag}.json", "w"), indent=1)
    return 0


def e0_cache_id():
    return {"manifest_sha256": sha256_file(f"{E0_CACHE}/manifest.jsonl"), "meta_sha256": sha256_file(f"{E0_CACHE}/meta.json")}


def cmd_read_int(tokens_dir):
    """Run only after the E1 tokens exist (ADD189 re-encode, pulled and sha-checked). Refuses an E0 folder. Writes out/RESULT_A189.json with the controls and ONE name."""
    man = f"{tokens_dir}/A189_E1_TOKENS.json"
    if not os.path.isfile(man):
        print("STOP no A189_E1_TOKENS.json in the token folder (an INT read on E0 tokens is meaningless)"); return 3
    meta = json.load(open(man))
    if meta.get("arm") != "E1_s0" or meta.get("n_ok") != 141 or meta.get("fails"):
        print("STOP token folder is not a complete E1_s0 re-encode"); return 3
    clips = clip_list()
    ref = json.load(open(f"{OUT}/REAL_CTLR_A189.json"))
    e0_ok = ref.get("e0_cache") == e0_cache_id()
    st_int, st_ctl, cells_int, cells_ctl, perm, ckpt_ok = {}, {}, {}, {}, [], True
    for base in ("s0", "s1"):
        for arm, d, tok in ((f"INT_{base}", st_int, tokens_dir), (f"CTLr_{base}", st_ctl, None)):
            sp = f"{OUT}/STATES_{arm}.npz"
            if not os.path.isfile(sp):
                save_states(extract_states(arm, tokens_dir=tok, a3=True), sp)
            d[base] = load_states(sp); ckpt_ok &= str(d[base]["ckpt_sha256"]) == BANKED_SHA[arm]
    fr = Frame(st_ctl["s0"])
    res = {"card": "ADD189", "alphas": list(A1.ALPHAS), "tier": "T0 diagnostic, never driving performance", "tokens_manifest": meta, "e0_cache": e0_cache_id(), "bases": {}}
    lb = {s: {} for s in STAGES}; lbm = {s: {} for s in STAGES}; pcl = []
    for base in ("s0", "s1"):
        ci_, ni = read_all(fr, stage_states(st_int[base])); cc_, nc_ = read_all(fr, stage_states(st_ctl[base]))
        perm += [dr2(ci_[f"perm|{s}"], fr.W)["dr2"] for s in STAGES] + [dr2(cc_[f"perm|{s}"], fr.W)["dr2"] for s in STAGES]
        con = {k: contrast(ci_[k], cc_[k], fr.W) for k in cc_ if not k.startswith("perm|")}
        for s in STAGES:
            lb[s][base] = con[f"{PRIMARY}|{s}"]["ci"][0]; lbm[s][base] = con[f"main|{s}"]["ci"][0]; pcl.append(contrast(ci_[f"perm|{s}"], cc_[f"perm|{s}"], fr.W)["ci"][0])
        res["bases"][base] = {"int": summarize(ci_, ni, fr.W), "ctlr": summarize(cc_, nc_, fr.W), "contrast_int_minus_ctlr": con,
                              "a3_lead_gap_skill": {"int": a3_skill(fr, st_int[base]), "ctlr": a3_skill(fr, st_ctl[base])}, "joint_change_reader": {"int": joint_known_answer(fr, st_int[base]), "ctlr": joint_known_answer(fr, st_ctl[base])}}
    s1_, _ = raw_token_stats(fr, tokens_dir, clips); s0_, _ = raw_token_stats(fr, E0_CACHE + "/clips", clips)
    raw = contrast(s1_, s0_, fr.W)
    res["control_raw_tokens_far"] = {"e1_minus_e0_dr2": raw, "e1": dr2(s1_, fr.W), "e0": dr2(s0_, fr.W)}
    res["control_permuted_dr2"] = perm
    res["controls"] = {"permuted_le_0.02": bool(all(x <= PERM_ABS for x in perm)), "permuted_contrast_lb_le_0": bool(all(x <= 0 for x in pcl)), "raw_e1_above_e0": raw["ci"][0] > 0, "ckpt_sha_match": bool(ckpt_ok), "e0_cache_unchanged": bool(e0_ok)}
    ok = controls_ok(perm, raw["ci"][0], ckpt_ok, e0_ok, pcl)
    res["lower_bounds_primary_30_60m"] = lb; res["lower_bounds_beside_0_60m"] = lbm; res["permuted_contrast_lower_bounds"] = pcl; res["amendment"] = "AM1 2b5bedaf"
    res["NAME"] = name_of(ok, lb)
    json.dump(res, open(f"{OUT}/RESULT_A189.json", "w"), indent=1)
    print("NAME", res["NAME"], json.dumps(res["controls"]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract"); ap.add_argument("--tokens-dir"); ap.add_argument("--read-ctlr", action="store_true"); ap.add_argument("--read-int", action="store_true")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--wide-alpha", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    set_alphas(a.wide_alpha or a.read_int)          # AM1: --read-int always uses the wide grid
    if a.extract:
        if a.extract.startswith("INT") and not a.tokens_dir:
            print("STOP INT states need --tokens-dir (the E1 tokens)"); return 3
        if a.extract.startswith("CTLr") and a.tokens_dir:
            print("STOP CTLr reads the E0 cache"); return 3
        st = extract_states(a.extract, tokens_dir=a.tokens_dir, limit=a.limit)
        save_states(st, f"{OUT}/STATES_{a.extract}.npz"); print("saved", a.extract, {k: v.shape for k, v in st.items() if hasattr(v, "shape")}); return 0
    if a.read_ctlr:
        return cmd_read_ctlr("_WIDEALPHA" if a.wide_alpha else "")
    if a.read_int:
        return cmd_read_int(a.tokens_dir)
    ap.print_help(); return 2


if __name__ == "__main__":
    sys.exit(main())
