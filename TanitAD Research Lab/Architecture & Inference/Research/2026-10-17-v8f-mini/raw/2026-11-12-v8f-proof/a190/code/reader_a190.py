"""reader_a190.py -- card ADD190 (PREREG_V8F_PROOF_ADD190.md, frozen): the lead distance in the world-model state at 30 to 60 m, read set P. T0 diagnostic, CPU only, no training.

  python -I reader_a190.py --plist                         # read set P: count and sha256 written FIRST (out/P_LIST.txt), stop under 150
  python -I reader_a190.py --time-check                    # frame index t means the same in ROWS2/LAB2 and the cache_union file (ego v, a, yaw rate, exact)
  python -I reader_a190.py --extract CTLr_s0               # states at the read rows -> out/STATES_<arm>.npz   (INT arms: --tokens-dir <E1 token folder>)
  python -I reader_a190.py --control1                      # banked ADD175 N2 4 x 10 predictions on the rows of P (no new fit) -> out/CONTROL1_A190.json
  python -I reader_a190.py --power-ctlr                    # control 1, planted power control and permuted labels on CTLr only (no INT state) -> out/POWER_CTLR_A190.json
  python -I reader_a190.py --read [--redact]               # all four states: controls, contrast INT - CTLr per base, ONE name -> out/RESULT_A190.json

Quantity (as ADD189 with AM1): dR2 = R2(state + ego) - R2(ego) of the lead gap, ridge with alphas 0.1 to 1e6, out of fold by clip (five folds, inner groups by clip), ego = speed,
acceleration, yaw rate over 11 frames (ROWS2 `egoh`). Rows = the rows of LAB2_MID.npz (t >= 10, lead at 30 to 60 m) of the clips of P. Stages TOK (adapter tokens, frame mean), L1, L2, L3.
Contrast INT - CTLr per base, ONE paired clip-cluster bootstrap (B 2,000). The four controls and the five names are pure functions (name_of, controls_ok)."""
import argparse, hashlib, json, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
WUA = os.environ.get("A190_WUA", "F:/TanitAD-scratch/v8proof/wua")
TREE = os.environ.get("A190_TREE", "F:/TanitAD-scratch/v8proof/a185/b2port/tree_a184/stack")
SK = os.environ.get("A190_SK", "")
for p in (WUA, TREE):
    if p not in sys.path:
        sys.path.insert(0, p)
if SK and SK not in sys.path:
    sys.path.append(SK)
import numpy as np
import wua_a1 as A1

WORK = os.environ.get("A190_WORK", "D:/tanitad/encdist/work")                  # ROWS2_MID.npz, LAB2_MID.npz (ADD175)
PREDS4 = os.environ.get("A190_PREDS4", "D:/tanitad/encdist/run/preds4")        # ADD175 N2 banked out-of-fold predictions
UNION = os.environ.get("A190_UNION", "D:/tanitad/cache_union/train")           # E0 tokens (pool4x10) + ego fields
V2EP = os.environ.get("A190_V2EP", "D:/tanitad/data/train600-256")
EXP_INT = os.environ.get("A190_EXP_INT", "D:/tanitad/rd188/exports")
EXP_CTL = os.environ.get("A190_EXP_CTL", "D:/tanitad/a190/exports")
EVAL_STATES = os.environ.get("A190_EVAL_STATES", "D:/tanitad/rd188/out/a189")  # ADD189 eval-141 states (beside: pooled read)
OUT = os.environ.get("A190_OUT", HERE.rsplit("/", 1)[0] + "/out")
if os.environ.get("A190_LAB"):
    A1.LAB = os.environ["A190_LAB"]
BANKED_SHA = {"INT_s0": "adf9543df93c9629bedf89f99d1104593ee946d5cbaa65d9a0b26ac3ab573111", "CTLr_s0": "9db0026b45e6d1afd2d20f31784ba6fb33d3c12846a742d0233f526860000e75",
              "INT_s1": "9cc109ff3d14b09b4d46f88ce5690bf1eb16ae95aa400dfd009c0e4bdab42d35", "CTLr_s1": "dae22d0f2eb20e3dd7b5ecabd4014b6a5e2c62e36a4ae32982a45efef992c83b"}
LORA_SHA = "a13d99db565b4fd19ee6b7f585296c5b6031da2e5f3dd529c48da30e4122df42"
STAGES = ("TOK", "L1", "L2", "L3")
NAMES = ("LEADSTATE2-INVALID", "LEADSTATE2-REACHES", "LEADSTATE2-STOPS-AT-L1", "LEADSTATE2-STOPS-AT-TOKENS", "LEADSTATE2-ABSENT")
WIDE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
P_MIN = int(os.environ.get("A190_PMIN", "150"))
PERM_ABS = 0.02
PLANT_R2, PLANT_R2_BESIDE = 0.15, 0.05
E0_ROUTE_TOL = 1e-3             # relative L2 of E0 re-encoded vs the cache field
E1_MIN_REL = 0.05               # an E1 token folder is far from E0 (ADD176 measured 0.39); below this it is refused as E0 tokens
H_EGO = A1.H
DT = 0.2                        # frame step of the cache grid (meta grid_dt)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def set_alphas():
    A1.ALPHAS = WIDE_ALPHAS


# ------------------------------------------------------------------------------------------------ read set P
def build_clip_list(mid_clips, union_ok, v2ep_ok):
    """P = clips of ADD175's mid read set whose E0 tokens are in cache_union and whose whole-clip frames are on box 2. Sorted. union_ok / v2ep_ok: callables clip -> bool."""
    return sorted(str(c) for c in mid_clips if union_ok(str(c)) and v2ep_ok(str(c)))


def clip_list_sha(clips):
    return hashlib.sha256("\n".join(clips).encode()).hexdigest()


def write_clip_list(path, clips):
    """Count and sha256 on the first line, written before any token is encoded. Returns (count, sha). Fewer than P_MIN clips: raises, nothing is written."""
    if len(clips) < P_MIN:
        raise RuntimeError(f"STOP read set has {len(clips)} clips, fewer than {P_MIN}: no name")
    sha = clip_list_sha(clips)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"count {len(clips)} sha256 {sha}\n" + "\n".join(clips) + "\n")
    os.replace(tmp, path)
    return len(clips), sha


def read_clip_list(path):
    L = open(path, encoding="utf-8").read().split("\n")
    head = L[0].split(); clips = [x for x in L[1:] if x.strip()]
    if head[0] != "count" or int(head[1]) != len(clips) or head[3] != clip_list_sha(clips):
        raise RuntimeError(f"{path}: count or sha256 of the clip list does not match its first line")
    return clips


def mid_tables(work=None):
    """ROWS2_MID.npz + LAB2_MID.npz of ADD175 (5,625 rows, 292 clips), checked against each other."""
    work = work or WORK
    z, l = np.load(f"{work}/ROWS2_MID.npz", allow_pickle=True), np.load(f"{work}/LAB2_MID.npz", allow_pickle=True)
    assert (z["clip_idx"] == l["clip_idx"]).all() and (z["t"] == l["t"]).all() and [str(c) for c in z["clips"]] == [str(c) for c in l["clips"]], "ROWS2 and LAB2 misaligned"
    assert [str(n) for n in l["names"]] == ["lead_gap"], l["names"]
    return {"clips": [str(c) for c in z["clips"]], "clip_idx": z["clip_idx"].astype(int), "t": z["t"].astype(int), "egoh": z["egoh"].astype(np.float64), "gap": l["Y"][:, 0].astype(np.float64)}


def rows_for_P(tab, P):
    """The read rows of P in canonical order (clip order of P, then t). Returns dict clips, ci (index into P), t, ego [N,33], gap [N], src_row (row of the 5,625 table)."""
    pos = {c: i for i, c in enumerate(P)}
    cl = tab["clips"]
    pidx = np.array([pos.get(cl[j], -1) for j in tab["clip_idx"]])
    src = np.where(pidx >= 0)[0]
    order = np.lexsort((tab["t"][src], pidx[src]))
    src = src[order]
    return {"clips": list(P), "ci": pidx[src].astype(int), "t": tab["t"][src], "ego": tab["egoh"][src], "gap": tab["gap"][src], "src_row": src}


def time_index_check(rows, load_ego):
    """Frame index t means the same thing in ROWS2/LAB2 and the cache file: the 33 ego columns of every row equal [v(t-10..t), a(t-10..t), yaw_rate(t-10..t)] of the cache file, and t < T.
    load_ego(clip) -> (v, a, yaw_rate) arrays of the whole clip. Returns {max_abs, rows, clips, PASS}."""
    worst, n = 0.0, 0
    for j, c in enumerate(rows["clips"]):
        m = np.where(rows["ci"] == j)[0]
        if len(m) == 0:
            continue
        v, a, yr = (np.asarray(x, np.float64) for x in load_ego(c))
        t = rows["t"][m]
        if t.max() >= len(v) or t.min() < H_EGO:
            return {"max_abs": float("inf"), "rows": int(n), "clips": len(rows["clips"]), "PASS": False, "why": f"{c}: t outside the cache clip (T {len(v)})"}
        for k, arr in enumerate((v, a, yr)):
            idx = t[:, None] + np.arange(-H_EGO, 1)[None, :]
            worst = max(worst, float(np.abs(rows["ego"][m][:, k * (H_EGO + 1):(k + 1) * (H_EGO + 1)] - arr[idx]).max()))
        n += len(m)
    return {"max_abs": worst, "rows": int(n), "clips": len(rows["clips"]), "PASS": bool(worst <= 1e-6)}


# ------------------------------------------------------------------------------------------------ frame and reader
class Frame190:
    """Everything a read needs that does not depend on the model: clips, folds, ego history, gap labels, bootstrap weights. Arrays are aligned row by row with the state files."""

    def __init__(self, clips, ci, t, ego, gap):
        self.clips = [str(c) for c in clips]; self.nc = len(self.clips)
        self.ci = np.asarray(ci).astype(int); self.t = np.asarray(t).astype(int)
        self.ego = np.asarray(ego, np.float64); self.gap = np.asarray(gap, np.float64)
        assert self.ego.shape == (len(self.ci), 3 * (H_EGO + 1)) and len(self.gap) == len(self.ci)
        self.fclip = A1.fold_of(self.clips); self.fo = self.fclip[self.ci]
        self.W = A1.boot_w(self.nc)

    def mask(self, kind="far"):
        ok = np.isfinite(self.ego).all(1) & np.isfinite(self.gap)
        if kind == "far":
            return ok & (self.gap >= 30.0) & (self.gap <= 60.0)
        if kind == "closing":
            return ok & np.isfinite(self.closing())
        raise KeyError(kind)

    def closing(self):
        """Beside only. Closing speed (positive = the gap closes) from the logged gap: -(gap[t+1] - gap[t-1]) / (2 dt) where rows t-1, t, t+1 of the same clip are all labelled; NaN elsewhere."""
        key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(self.ci, self.t))}
        out = np.full(len(self.ci), np.nan)
        for i, (c, t) in enumerate(zip(self.ci, self.t)):
            a, b = key.get((int(c), int(t) - 1)), key.get((int(c), int(t) + 1))
            if a is not None and b is not None:
                out[i] = -(self.gap[b] - self.gap[a]) / (2 * DT)
        return out

    def permuted_gap(self, seed=7):
        """Clip-permuted labels: row (c, t) gets the label of (perm[c], t); NaN where that frame is not a read row (ADD155 control c1)."""
        rng = np.random.default_rng(seed)
        perm = np.arange(self.nc)
        while self.nc > 1 and (perm == np.arange(self.nc)).any():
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
    """dR2(a) - dR2(b) on the SAME rows, ONE bootstrap draw per resample (paired by clip)."""
    one = np.ones(len(sa["n"]))
    assert np.allclose(sa["syy"], sb["syy"]) and np.allclose(sa["se"], sb["se"]), "paired contrast needs identical rows and ego reader"
    d0 = (sb["sf"].sum() - sa["sf"].sum()) / _sst(sa, one)
    sst = np.array([_sst(sa, w) for w in W]); db = (W @ sb["sf"] - W @ sa["sf"]) / sst
    return {"contrast": float(d0), "ci": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]}


def read_state(fr, X, y, m):
    """Out-of-fold ridge of y on [X, ego] and on [ego] only, rows m -> clip statistics. Returns (stats, n rows used)."""
    ci, fo = fr.ci[m], fr.fo[m]
    pf = A1.oof_ridge(np.concatenate([X[m], fr.ego[m]], 1), y[m], ci, fo)
    pe = A1.oof_ridge(fr.ego[m], y[m], ci, fo)
    ok = np.isfinite(pf) & np.isfinite(pe)
    return clip_stats(y[m][ok], pf[ok], pe[ok], ci[ok], fr.nc), int(ok.sum())


def read_all(fr, states, with_perm=True, with_closing=False):
    """states {stage: [N, D]} -> ({cell: clip stats}, {cell: n}). Cells: far|<stage> (card), perm|<stage> (clip-permuted gap), closing|<stage> (beside)."""
    out, n = {}, {}
    gp = fr.permuted_gap() if with_perm else None
    cl = fr.closing() if with_closing else None
    for s in STAGES:
        X = states[s].astype(np.float64)
        out[f"far|{s}"], n[f"far|{s}"] = read_state(fr, X, fr.gap, fr.mask("far"))
        if with_perm:
            mp = np.isfinite(fr.ego).all(1) & np.isfinite(gp) & (gp >= 30.0) & (gp <= 60.0)
            out[f"perm|{s}"], n[f"perm|{s}"] = read_state(fr, X, gp, mp)
        if with_closing:
            out[f"closing|{s}"], n[f"closing|{s}"] = read_state(fr, X, cl, fr.mask("closing"))
    return out, n


# ------------------------------------------------------------------------------------------------ the names (card section 5, first matching) and the controls (section 4)
def name_of(controls_ok, lb):
    """lb: {stage: {base: lower bound of the dR2 contrast INT - CTLr at 30 to 60 m}}. Returns one of NAMES, in the card's order."""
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


def controls_ok(c1_ok, plant_lb, perm_dr2, perm_contrast_lb, ckpt_ok, route_ok, break_refused, n_p_ok=True):
    """Any failure = row 1. c1_ok: banked 4 x 10 predictions, E1_s0 - E0 lower bound above 0 at both read seeds. plant_lb: lower bounds of planted-minus-unplanted (R2 0.15) at L2, every base, above 0.
    perm_dr2: every clip-permuted dR2 <= +0.02; perm_contrast_lb: no permuted contrast with a lower bound above 0. ckpt_ok: sha256 of all four models. route_ok: E0 route control. break_refused: E0 tokens handed to INT are refused."""
    return bool(c1_ok and all(x > 0 for x in plant_lb) and all(x <= PERM_ABS for x in perm_dr2) and all(x <= 0 for x in perm_contrast_lb) and ckpt_ok and route_ok and break_refused and n_p_ok)


def r2_diff_boot(y, pa, pb, ci, W):
    """Paired clip bootstrap of R2(pa) - R2(pb) on the same rows (the estimator of train173.r2_boot: SSE per clip, total sum of squares per resample)."""
    nc = W.shape[1]; S = lambda v: np.bincount(ci, weights=v, minlength=nc)
    n, sy, syy = S(np.ones(len(y))), S(y), S(y ** 2)
    sst0 = syy.sum() - sy.sum() ** 2 / n.sum(); sst = (W @ syy) - (W @ sy) ** 2 / (W @ n)
    ea, eb = S((y - pa) ** 2), S((y - pb) ** 2)
    d = (W @ eb - W @ ea) / sst
    return {"delta": float((eb.sum() - ea.sum()) / sst0), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "r2_a": float(1 - ea.sum() / sst0), "r2_b": float(1 - eb.sum() / sst0)}


def control1(preds_dir, rows):
    """ADD175 N2's banked out-of-fold predictions (preds4/<arm>.npz: P0, P1 per read seed, y, ci aligned to ROWS2_MID), restricted to the rows of P: E1_s0 - E0, paired clip bootstrap, no new fit."""
    e0, e1 = np.load(f"{preds_dir}/E0.npz"), np.load(f"{preds_dir}/E1_s0.npz")
    src = rows["src_row"]
    assert (e0["y"] == e1["y"]).all() and np.allclose(e0["y"][src], rows["gap"]), "banked predictions are not aligned to the read rows"
    ci = rows["ci"]; W = A1.boot_w(len(rows["clips"]))
    out = {"rows": int(len(src)), "clips": int(len(np.unique(ci)))}
    for sd in (0, 1):
        out[f"seed{sd}"] = r2_diff_boot(e0["y"][src], e1[f"P{sd}"][src], e0[f"P{sd}"][src], ci, W)
    out["PASS"] = bool(all(out[f"seed{sd}"]["ci"][0] > 0 for sd in (0, 1)))
    return out


# ------------------------------------------------------------------------------------------------ planted power control (section 4, control 2)
def plant_direction(Z, gap, r2, seed=11):
    """The gap written into the state Z along ONE fixed random unit direction u. The projection of Z on u is replaced by s*std + mean (natural scale kept) with s = sqrt(r2) z(gap) + sqrt(1-r2) e,
    e an exactly orthogonal unit-variance noise, so that the direction ALONE reads the gap at R2 = r2 in closed form (corr(s, z(gap))^2 = r2 exactly on these rows). The rest of Z is left as it is."""
    Z = np.asarray(Z, np.float64); rng = np.random.default_rng(seed)
    u = rng.normal(size=Z.shape[1]); u /= np.linalg.norm(u)
    g = np.asarray(gap, np.float64); m = np.isfinite(g)
    gz = np.zeros(len(g)); gz[m] = (g[m] - g[m].mean()) / g[m].std()
    e = rng.normal(size=len(g)); e[~m] = 0.0
    A = np.stack([np.ones(m.sum()), gz[m]], 1)
    e[m] = e[m] - A @ np.linalg.lstsq(A, e[m], rcond=None)[0]
    e[m] /= e[m].std()
    s = np.zeros(len(g)); s[m] = np.sqrt(r2) * gz[m] + np.sqrt(1 - r2) * e[m]
    p0 = Z @ u
    mu, sd = p0[m].mean(), p0[m].std()
    p1 = p0.copy(); p1[m] = mu + s[m] * sd
    return Z + (p1 - p0)[:, None] * u[None, :]


def plant_closed_form_r2(Zp, Z, gap, seed=11):
    """R2 of the gap read from the planted direction alone (one-column linear fit), for the check that it equals the planted value."""
    u = np.random.default_rng(seed).normal(size=Z.shape[1]); u /= np.linalg.norm(u)
    p = Zp @ u; m = np.isfinite(gap)
    return float(np.corrcoef(p[m], gap[m])[0, 1] ** 2)


# ------------------------------------------------------------------------------------------------ the E0-as-INT refusal (section 4, control 4)
def refuse_if_e0(manifest, rel_l2_vs_e0, n_clips):
    """INT states may only be read on an E1_s0 token folder of this card. Returns a refusal reason or None. manifest: parsed A190_E1_TOKENS.json or None; rel_l2_vs_e0: per-clip relative L2 of the
    folder's tokens to the E0 field, for a few clips (E1 is about 0.39 away; an E0 folder is 0)."""
    if not manifest:
        return "no A190_E1_TOKENS.json in the token folder (E0 tokens, or an incomplete folder)"
    if manifest.get("arm") != "E1_s0" or manifest.get("lora_sha256") != LORA_SHA:
        return "token folder is not the E1_s0 re-encode of this card"
    if manifest.get("n_ok") != n_clips or manifest.get("fails"):
        return "token folder is not complete"
    if not rel_l2_vs_e0 or min(rel_l2_vs_e0) < E1_MIN_REL:
        return f"token folder is indistinguishable from E0 (min relative L2 {min(rel_l2_vs_e0) if rel_l2_vs_e0 else None})"
    return None


def check_int_tokens(tokens_dir, P, union_dir=None, k=3):
    """Reads the manifest and the first k clips of the folder against the E0 field. Returns the refusal reason or None."""
    import torch
    union_dir = union_dir or UNION
    mp = f"{tokens_dir}/A190_E1_TOKENS.json"
    man = json.load(open(mp)) if os.path.isfile(mp) else None
    rel = []
    for c in P[:: max(1, len(P) // k)][:k]:
        p = f"{tokens_dir}/{c}.pt"
        if not os.path.isfile(p):
            return f"clip file missing: {c}"
        x = torch.load(p, map_location="cpu", weights_only=False)["pool4x10"].float().numpy().astype(np.float64)
        y = torch.load(f"{union_dir}/clips/{c}.pt", map_location="cpu", weights_only=False)["pool4x10"].float().numpy().astype(np.float64)
        rel.append(float(np.linalg.norm(x - y) / np.linalg.norm(y)))
    return refuse_if_e0(man, rel, len(P))


# ------------------------------------------------------------------------------------------------ model and states
def load_model(arm):
    import torch
    from tanitad.models import v8f_mini as M
    d = EXP_INT if arm.startswith("INT") else EXP_CTL
    p = f"{d}/{arm}/ckpt_cfgstripped.pt"
    got = sha256_file(p)
    if got != BANKED_SHA[arm]:
        raise RuntimeError(f"{arm} checkpoint sha {got} != banked {BANKED_SHA[arm]}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = M.V8FMini(M.V8FMiniConfig(**ck["cfg"]), M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    m.load_state_dict(ck["model"], strict=True)
    return m.eval(), got


def extract_states(arm, P, rows, tokens_dir=None, union_dir=None, log=print):
    """States of one model at the read rows. tokens_dir None = the E0 tokens of cache_union (CTLr); else a folder of <clip>.pt {'pool4x10'} (the E1 re-encode, INT). Whole clips are run through
    the model, then the rows (clip, t) are picked. Also RAW: the frame mean of the input tokens (1,024 dims) at the rows (beside)."""
    import torch
    union_dir = union_dir or UNION
    if arm.startswith("CTLr") and tokens_dir:
        raise RuntimeError("STOP CTLr reads the E0 tokens of cache_union")
    if arm.startswith("INT"):
        if not tokens_dir:
            raise RuntimeError("STOP INT states need --tokens-dir (the E1 tokens)")
        why = check_int_tokens(tokens_dir, P, union_dir)
        if why:
            raise RuntimeError("STOP INT read refused: " + why)
    torch.set_num_threads(int(os.environ.get("A190_THREADS", "4")))
    m, sha = load_model(arm)
    N = len(rows["ci"]); acc = {"TOK": None, "L1": None, "L2": None, "L3": None, "RAW": None}
    t0 = time.time()
    with torch.no_grad():
        for j, c in enumerate(P):
            idx = np.where(rows["ci"] == j)[0]
            if len(idx) == 0:
                continue
            e0 = torch.load(f"{union_dir}/clips/{c}.pt", map_location="cpu", weights_only=False)["pool4x10"]
            x = e0 if tokens_dir is None else torch.load(f"{tokens_dir}/{c}.pt", map_location="cpu", weights_only=False)["pool4x10"]
            if tuple(x.shape) != tuple(e0.shape):
                raise RuntimeError(f"{c}: token shape {tuple(x.shape)} vs E0 {tuple(e0.shape)}")
            x = x.float()[None]
            adapt = m._encode({"feats": x})[0]
            z1 = m.wm.z1(adapt[None])[0]; z2 = m.wm.stack.encoders[0](z1); z3 = m.wm.stack.encoders[1](z2)
            t = rows["t"][idx]
            assert t.max() < adapt.shape[0], (c, t.max(), adapt.shape)
            cur = {"TOK": adapt.mean(1), "L1": z1, "L2": z2, "L3": z3, "RAW": x[0].mean(1)}
            for k, v in cur.items():
                if acc[k] is None:
                    acc[k] = np.full((N, v.shape[-1]), np.nan, np.float32)
                acc[k][idx] = v[torch.as_tensor(t)].float().numpy()
            if (j + 1) % 30 == 0:
                log(f"[a190 {arm}] {j + 1}/{len(P)} {time.time() - t0:.0f}s")
    out = dict(acc)
    out["ckpt_sha256"] = np.array(sha); out["ci"] = rows["ci"].astype(np.int32); out["t"] = rows["t"].astype(np.int32)
    return out


def save_states(st, path):
    tmp = path + ".part.npz"
    np.savez(tmp, **st); os.replace(tmp, path)


def load_states(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def stage_states(st):
    return {s: st[s] for s in STAGES}


# ------------------------------------------------------------------------------------------------ the read: controls, contrast, name
def _fin(x):
    return bool(np.isfinite(x).all()) if isinstance(x, np.ndarray) else bool(np.isfinite(x))


def redact(o):
    """Rehearsal output: every number under a contrast / dR2 key becomes a finite flag, the name is dropped. The card's data stay unseen."""
    if isinstance(o, dict):
        return {k: redact(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [redact(v) for v in o]
    if isinstance(o, float):
        return "finite" if np.isfinite(o) else "NOT-FINITE"
    return o


def assemble(fr, st_int, st_ctl, c1, route_ok, ckpt_ok, break_refused, e0_cache_ok=True, extra=None):
    """The whole decision on states already extracted. st_int / st_ctl: {base: {stage: array, RAW: array}}; c1: control1() output (or a stand-in dict with PASS); returns the result dict with ONE name."""
    bases = sorted(st_ctl)
    res = {"card": "ADD190", "alphas": list(A1.ALPHAS), "tier": "T0 diagnostic (logged frames, teacher-forced states), never driving performance", "n_rows": int(len(fr.ci)), "n_clips": fr.nc,
           "estimator": "episode-cluster bootstrap over the clips of P (B %d), paired INT - CTLr per base, out-of-fold ridge by clip (5 folds). Says what the state carries on clips both sides trained on, not generalisation." % len(fr.W),
           "bases": {}}
    lb = {s: {} for s in STAGES}; perm_dr2, pcl, plant_lb, plant_beside = [], [], [], {}
    for b in bases:
        ci_, ni = read_all(fr, stage_states(st_int[b]), with_closing=True); cc_, nc_ = read_all(fr, stage_states(st_ctl[b]), with_closing=True)
        perm_dr2 += [dr2(ci_[f"perm|{s}"], fr.W)["dr2"] for s in STAGES] + [dr2(cc_[f"perm|{s}"], fr.W)["dr2"] for s in STAGES]
        con = {k: contrast(ci_[k], cc_[k], fr.W) for k in cc_ if not k.startswith("perm|")}
        for s in STAGES:
            lb[s][b] = con[f"far|{s}"]["ci"][0]; pcl.append(contrast(ci_[f"perm|{s}"], cc_[f"perm|{s}"], fr.W)["ci"][0])
        pl = {}
        for r2 in (PLANT_R2, PLANT_R2_BESIDE):
            sp, _ = read_state(fr, plant_direction(st_ctl[b]["L2"], fr.gap, r2), fr.gap, fr.mask("far"))
            pl[str(r2)] = contrast(sp, cc_["far|L2"], fr.W)
        plant_lb.append(pl[str(PLANT_R2)]["ci"][0]); plant_beside[b] = pl
        raw = None
        if "RAW" in st_int[b] and "RAW" in st_ctl[b]:
            s1, _ = read_state(fr, st_int[b]["RAW"].astype(np.float64), fr.gap, fr.mask("far")); s0, _ = read_state(fr, st_ctl[b]["RAW"].astype(np.float64), fr.gap, fr.mask("far"))
            raw = {"e1_minus_e0_frame_mean_tokens": contrast(s1, s0, fr.W)}
        res["bases"][b] = {"int": summarize(ci_, ni, fr.W), "ctlr": summarize(cc_, nc_, fr.W), "contrast_int_minus_ctlr": con, "planted_minus_unplanted_L2": pl, "raw_tokens_beside": raw}
    res["control_permuted_dr2"] = perm_dr2; res["permuted_contrast_lower_bounds"] = pcl
    res["controls"] = {"1_banked_tokens_carry_it": bool(c1.get("PASS")), "2_planted_power_lb_gt0_both_bases": bool(all(x > 0 for x in plant_lb)), "3_permuted_dr2_le_0.02": bool(all(x <= PERM_ABS for x in perm_dr2)),
                       "3_permuted_contrast_lb_le_0": bool(all(x <= 0 for x in pcl)), "4_ckpt_sha_all_four": bool(ckpt_ok), "4_e0_route": bool(route_ok), "4_e0_tokens_as_int_refused": bool(break_refused), "e0_cache_unchanged": bool(e0_cache_ok)}
    ok = controls_ok(c1.get("PASS"), plant_lb, perm_dr2, pcl, ckpt_ok and e0_cache_ok, route_ok, break_refused)
    res["control1"] = c1; res["lower_bounds_30_60m"] = lb; res["controls_ok"] = bool(ok); res["NAME"] = name_of(ok, lb)
    if extra:
        res.update(extra)
    return res


def summarize(cells, n, W):
    return {k: dict(dr2(v, W), n=n[k]) for k, v in cells.items()}


def pooled_beside(fr, st_int, st_ctl, eval_dir=None):
    """Beside, deciding nothing: the same read on P and eval-141 pooled (eval rows: lead gap 30 to 60 m, t >= 10, labels of WUA_LABELS, states of ADD189). Returns {base: {stage: contrast}} or a reason."""
    eval_dir = eval_dir or EVAL_STATES
    try:
        Lb = np.load(A1.LAB, allow_pickle=True); names = [str(n) for n in Lb["names"]]
        sets = {}
        for b in sorted(st_ctl):
            sets[b] = {a: load_states(f"{eval_dir}/STATES_{a}_{b}.npz") for a in ("INT", "CTLr")}
    except Exception as e:                                                                   # noqa: BLE001
        return {"skipped": f"{type(e).__name__}: {e}"[:200]}
    out = {}
    for b in sorted(st_ctl):
        se = sets[b]["CTLr"]; n = len(se["clip_idx"])
        ci = se["clip_idx"].astype(int); t = se["t"].astype(int)
        gap = Lb["Y"][:n, names.index("lead_gap")].astype(np.float64)
        ego = np.full((n, 3 * (H_EGO + 1)), np.nan)
        for i in np.where(t >= H_EGO)[0]:
            ego[i] = np.concatenate([se["v"][i - H_EGO:i + 1], se["a"][i - H_EGO:i + 1], se["yaw_rate"][i - H_EGO:i + 1]])
        keep = np.where(np.isfinite(ego).all(1) & np.isfinite(gap) & (gap >= 30) & (gap <= 60))[0]
        eclips = ["eval141:" + str(c) for c in se["clips"]]
        ci_all = np.concatenate([fr.ci, fr.nc + ci[keep]]); t_all = np.concatenate([fr.t, t[keep]])
        frp = Frame190(list(fr.clips) + eclips, ci_all, t_all, np.concatenate([fr.ego, ego[keep]]), np.concatenate([fr.gap, gap[keep]]))
        mk = frp.mask("far"); ob = {}
        for s in STAGES:
            si, _ = read_state(frp, np.concatenate([st_int[b][s], sets[b]["INT"][s][keep]]).astype(np.float64), frp.gap, mk)
            sc, _ = read_state(frp, np.concatenate([st_ctl[b][s], sets[b]["CTLr"][s][keep]]).astype(np.float64), frp.gap, mk)
            ob[s] = contrast(si, sc, frp.W)
        out[b] = {"rows": int(len(frp.ci)), "clips": frp.nc, "contrast_int_minus_ctlr": ob}
    return out


# ------------------------------------------------------------------------------------------------ CLI
def mid_rows(plist_path):
    P = read_clip_list(plist_path)
    return P, rows_for_P(mid_tables(), P)


def frame_of(rows):
    return Frame190(rows["clips"], rows["ci"], rows["t"], rows["ego"], rows["gap"])


def cmd_plist(plist_path):
    import torch  # noqa: F401  (cache files are torch files; only their names are listed here)
    tab = mid_tables()
    man = {json.loads(l)["clip"] for l in open(f"{UNION}/manifest.jsonl", encoding="utf-8") if l.strip()}
    P = build_clip_list(tab["clips"], lambda c: c in man and os.path.isfile(f"{UNION}/clips/{c}.pt"), lambda c: os.path.isfile(f"{V2EP}/{c}.v2ep.pt"))
    if os.environ.get("A190_MAXP"):
        k = int(os.environ["A190_MAXP"]); P = P[:: max(1, len(P) // k)][:k]
    n, sha = write_clip_list(plist_path, P)
    print(f"P clips {n} sha256 {sha}", flush=True)
    return 0


def cmd_time_check(plist_path):
    import torch
    P, rows = mid_rows(plist_path)

    def load(c):
        d = torch.load(f"{UNION}/clips/{c}.pt", map_location="cpu", weights_only=False)
        return d["v"].numpy(), d["a"].numpy(), d["yaw_rate"].numpy()
    r = time_index_check(rows, load)
    os.makedirs(OUT, exist_ok=True)
    json.dump(r, open(f"{OUT}/TIME_CHECK_A190.json", "w"), indent=1); print("time check", json.dumps(r), flush=True)
    return 0 if r["PASS"] else 3


def cmd_control1(plist_path):
    set_alphas()
    P, rows = mid_rows(plist_path)
    r = control1(PREDS4, rows)
    json.dump(r, open(f"{OUT}/CONTROL1_A190.json", "w"), indent=1)
    print("control 1", json.dumps({k: (v if k in ("rows", "clips", "PASS") else {"delta": round(v["delta"], 4), "ci": [round(x, 4) for x in v["ci"]]}) for k, v in r.items()}), flush=True)
    return 0 if r["PASS"] else 3


def cmd_power_ctlr(plist_path):
    """Control 1, the planted power control (R2 0.15 and 0.05) and the permuted-label read on CTLr alone: no INT state exists in this command."""
    set_alphas()
    P, rows = mid_rows(plist_path); fr = frame_of(rows)
    c1 = control1(PREDS4, rows)
    res = {"card": "ADD190", "object": "CTLr only (E0 tokens); no INT state, no INT - CTLr contrast", "rows": int(len(fr.ci)), "clips": fr.nc, "control1": c1, "bases": {}}
    ok2, permok = [], []
    for b in ("s0", "s1"):
        st = load_states(f"{OUT}/STATES_CTLr_{b}.npz")
        assert (st["ci"] == rows["ci"]).all() and (st["t"] == rows["t"]).all(), "states misaligned with the read rows"
        cells, n = read_all(fr, stage_states(st), with_closing=True)
        summ = summarize(cells, n, fr.W)
        pl = {}
        for r2 in (PLANT_R2, PLANT_R2_BESIDE):
            Zp = plant_direction(st["L2"], fr.gap, r2)
            sp, _ = read_state(fr, Zp, fr.gap, fr.mask("far"))
            pl[str(r2)] = dict(contrast(sp, cells["far|L2"], fr.W), closed_form_r2_of_direction=plant_closed_form_r2(Zp, st["L2"], fr.gap))
        ok2.append(pl[str(PLANT_R2)]["ci"][0] > 0); permok += [summ[f"perm|{s}"]["dr2"] <= PERM_ABS for s in STAGES]
        res["bases"][b] = {"ckpt_sha256": str(st["ckpt_sha256"]), "dr2": summ, "planted_minus_unplanted_L2": pl}
    res["power_control_lb_gt0_both_bases"] = bool(all(ok2)); res["permuted_dr2_le_0.02_all"] = bool(all(permok))
    json.dump(res, open(f"{OUT}/POWER_CTLR_A190.json", "w"), indent=1)
    print("power CTLr: control1", c1["PASS"], "planted 0.15 lb>0 both bases", res["power_control_lb_gt0_both_bases"], "perm ok", res["permuted_dr2_le_0.02_all"], flush=True)
    for b in ("s0", "s1"):
        print(b, "planted0.15", json.dumps(res["bases"][b]["planted_minus_unplanted_L2"]["0.15"]), "planted0.05", json.dumps(res["bases"][b]["planted_minus_unplanted_L2"]["0.05"]), flush=True)
    print("control1", json.dumps({k: c1[k] for k in ("seed0", "seed1")}), flush=True)
    return 0


def cmd_read(plist_path, redact_out=False, route_json=None):
    set_alphas()
    P, rows = mid_rows(plist_path); fr = frame_of(rows)
    st_int, st_ctl, ckpt_ok = {}, {}, True
    for b in ("s0", "s1"):
        for arm, d in ((f"INT_{b}", st_int), (f"CTLr_{b}", st_ctl)):
            d[b] = load_states(f"{OUT}/STATES_{arm}.npz")
            ckpt_ok &= str(d[b]["ckpt_sha256"]) == BANKED_SHA[arm]
            assert (d[b]["ci"] == rows["ci"]).all() and (d[b]["t"] == rows["t"]).all(), f"{arm}: states misaligned with the read rows"
    route = json.load(open(route_json or f"{OUT}/E0_ROUTE_A190.json")) if os.path.isfile(route_json or f"{OUT}/E0_ROUTE_A190.json") else {"PASS": False}
    tc = json.load(open(f"{OUT}/TIME_CHECK_A190.json")) if os.path.isfile(f"{OUT}/TIME_CHECK_A190.json") else {"PASS": False}
    c1 = control1(PREDS4, rows)
    why = check_int_tokens(UNION + "/clips", P)                                        # the deliberate break: E0 tokens handed to the INT read
    refused = why is not None
    extra = {"time_index_check": tc, "e0_route_control": route, "e0_as_int_refusal_reason": why, "read_set": {"count": len(P), "sha256": clip_list_sha(P)}, "n_p_ok": len(P) >= P_MIN, "beside_0_60m": "not computed: LAB2_MID.npz holds the 30 to 60 m bin only; no 0 to 60 m label source exists for P",
             "pooled_with_eval141_beside": pooled_beside(fr, st_int, st_ctl)}
    res = assemble(fr, st_int, st_ctl, c1, bool(route.get("PASS")) and bool(tc.get("PASS")), ckpt_ok, refused, extra=extra)
    if redact_out:
        res = redact(res); res["NAME"] = "REDACTED-REHEARSAL"; res["note"] = "rehearsal: every number replaced by a finite flag"
    json.dump(res, open(f"{OUT}/RESULT_A190.json", "w"), indent=1)
    print("NAME", res["NAME"], json.dumps(res["controls"]) if not redact_out else "(redacted)", flush=True)
    return 0


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--plist", action="store_true"); ap.add_argument("--time-check", action="store_true"); ap.add_argument("--extract"); ap.add_argument("--tokens-dir")
    ap.add_argument("--control1", action="store_true"); ap.add_argument("--power-ctlr", action="store_true"); ap.add_argument("--read", action="store_true"); ap.add_argument("--redact", action="store_true")
    ap.add_argument("--plist-file"); ap.add_argument("--boot", type=int, default=0, help="rehearsal only: cut the bootstrap to this many draws")
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    pl = a.plist_file or f"{OUT}/P_LIST.txt"
    if a.boot:
        A1.B_BOOT = a.boot
    if a.plist:
        return cmd_plist(pl)
    if a.time_check:
        return cmd_time_check(pl)
    if a.extract:
        P, rows = mid_rows(pl)
        st = extract_states(a.extract, P, rows, tokens_dir=a.tokens_dir)
        save_states(st, f"{OUT}/STATES_{a.extract}.npz"); print("saved", a.extract, {k: v.shape for k, v in st.items() if hasattr(v, "shape")}, flush=True); return 0
    if a.control1:
        return cmd_control1(pl)
    if a.power_ctlr:
        return cmd_power_ctlr(pl)
    if a.read:
        return cmd_read(pl, a.redact)
    ap.print_help(); return 2


if __name__ == "__main__":
    sys.exit(main())
