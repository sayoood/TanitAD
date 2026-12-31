"""reader_a191.py -- card ADD191 (WMHEAD), PREREG_V8F_PROOF_ADD191.md (frozen): does the world model's state know something about the planner's own errors?
T0 diagnostic, CPU, numpy only, no training. Reads the per-checkpoint feature dumps written by dump_a191.py.

  python -I reader_a191.py --control1 --feat-dir D --out O      # plan recomputed here vs the banked tick-0 plans (control 1), per checkpoint
  python -I reader_a191.py --detect   --feat-dir D --out O      # planted blocks on F0 only: oracle (R2 0.30, control 3) and the detection limit {0.02, 0.05, 0.10}
  python -I reader_a191.py --read     --feat-dir D --out O      # all: contrasts E and I, 40 permutations, controls 1-4, ONE name -> RESULT_A191.json
  --boot B (default 2000)  --nperm P (default 40)  --redact (rehearsal: every number of the card's own data becomes a finite flag)

Targets (card section 2), residual = plan - logged, same time base: signed speed error at 2, 4, 6 s (LON) and signed lateral offset error at 2, 4, 6 s (LAT). Speed at knot k (0.2 s steps) of a path is
|p_k - p_(k-2)| / 0.4 (the same function for the plan and the logged future); lateral offset is the y coordinate in the ego frame of the tick. Feature sets: F0 = ego history + O trunk state (PCA 64) + the plan
(speed and lateral offset at 1..6 s) + nav; F1 = F0 + L1, L2, L3 at the tick (PCA 64 each); F2 = F1 + imagined L1 (2 s), L2 (6 s), L3 (12 s) (PCA 64 each). PCA is fitted per outer fold on the training rows.
Read: ridge, alphas 0.1 .. 1e6 chosen per target by 3 inner groups of clips, five outer folds by clip (sha256 of the clip id, as ADD189). R2 against the fold's training mean; LON / LAT score = mean R2 of its three targets.
Contrasts E = F1 - F0 and I = F2 - F1, clip-cluster bootstrap on per-clip sums, 95 % interval. Present = lower bound above 0 AND value above the 95th percentile of the permutations (the added block exchanged between clips of
the same speed band, three bands by mean speed), on both bases, on LON or LAT. The four names are pure functions (name_of); each control is a pure function that has a failing case in test_a191.py."""
import argparse, hashlib, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np

DT = 0.2
FAM = {"LON": (0, 1, 2), "LAT": (3, 4, 5)}
FAMS = ("LON", "LAT")
TARGETS = ("lon_speed_2s", "lon_speed_4s", "lon_speed_6s", "lat_off_2s", "lat_off_4s", "lat_off_6s")
KNOT_T = (10, 20, 30)                      # 2, 4, 6 s
KNOT_PLAN = (5, 10, 15, 20, 25, 30)        # 1 .. 6 s
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
NCOMP = 64
NPERM = 40
B_BOOT = 2000
BASES = ("RH_s0", "RH_s1")
BESIDE = ("C0R1Bb_s0", "C0R0Bb_s0")
NAMES = ("WMHEAD-INVALID", "WMHEAD-IMAGINED", "WMHEAD-ENCODED", "WMHEAD-NONE")
PERM_MEAN_MAX = 0.005
C1_TOL = 1e-3
ORACLE_R2 = 0.30
DET_LEVELS = (0.02, 0.05, 0.10)
CKPT_SHA = {"RH_s0": "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5", "RH_s1": "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9",
            "C0R1Bb_s0": "3ffeb7ceb99bc4e776aba6913e969727b724ff46fee0e113f04803976a3e5d6b"}
ENC_KEYS, IMAG_KEYS = ("L1", "L2", "L3"), ("I1", "I2", "I3")


# ------------------------------------------------------------------------------------------------ targets and plan features (pure)
def _full(P):
    P = np.asarray(P, np.float64)
    return np.concatenate([np.zeros(P.shape[:-2] + (1, 2)), P], axis=-2)           # knot 0 = the ego origin


def speed_at(P, k):
    """Speed of a path P [..., 30, 2] at knot k (0.2 s steps, k >= 2): |p_k - p_(k-2)| / 0.4 s. Used for the plan and for the logged future alike."""
    F = _full(P)
    return np.linalg.norm(F[..., k, :] - F[..., k - 2, :], axis=-1) / (2 * DT)


def lat_at(P, k):
    return _full(P)[..., k, 1]


def targets(plan, gt):
    """[N, 6]: LON speed error at 2/4/6 s, LAT offset error at 2/4/6 s, plan minus logged. NaN where the logged future is missing at that horizon (that target only)."""
    cols = [speed_at(plan, k) - speed_at(gt, k) for k in KNOT_T] + [lat_at(plan, k) - lat_at(gt, k) for k in KNOT_T]
    return np.stack(cols, 1)


def plan_features(plan):
    """[N, 12]: the plan's own speed and lateral offset at 1..6 s (card F0)."""
    return np.stack([speed_at(plan, k) for k in KNOT_PLAN] + [lat_at(plan, k) for k in KNOT_PLAN], 1)


# ------------------------------------------------------------------------------------------------ folds, bands, permutations (pure)
def fold_of(clips):
    return np.array([int(hashlib.sha256(str(c).encode()).hexdigest()[:8], 16) % 5 for c in clips])


def inner_groups(cl_tr):
    u = np.unique(cl_tr)
    g = {c: i % 3 for i, c in enumerate(np.random.default_rng(1).permutation(u))}
    return np.array([g[c] for c in cl_tr])


def speed_bands(ci, speed, nc):
    """Three bands of clips by mean speed at the tick (terciles over clips). Returns band [nc] in {0, 1, 2}."""
    m = np.array([speed[ci == c].mean() if (ci == c).any() else np.nan for c in range(nc)])
    q = np.nanquantile(m, [1 / 3, 2 / 3])
    return np.digitize(m, q)


def perm_src(ci, band, nc, seed):
    """Row map of ONE permutation: the clips of a speed band are cycled among themselves in a random order (no clip keeps its own block when the band has two or more clips); window k of a clip takes the block row
    of window (k mod n_donor) of its donor clip. Returns src [N] (row index into the block)."""
    rng = np.random.default_rng(10_000 + seed)
    rows = [np.where(ci == c)[0] for c in range(nc)]
    donor = np.arange(nc)
    for b in np.unique(band):
        mem = np.where(band == b)[0]
        if len(mem) < 2:
            continue
        o = rng.permutation(mem)
        donor[o] = np.roll(o, -1)
    src = np.arange(len(ci))
    for c in range(nc):
        d = rows[donor[c]]
        if len(d) == 0 or len(rows[c]) == 0:
            continue
        src[rows[c]] = d[np.arange(len(rows[c])) % len(d)]
    return src


# ------------------------------------------------------------------------------------------------ PCA and ridge (numpy only)
def pca_scores(X, tr, k=None):
    """Scores of ALL rows on the first k principal axes fitted on the rows `tr` (bool) only."""
    k = k or NCOMP
    X = np.asarray(X, np.float64)
    mu = X[tr].mean(0)
    _, s, Vt = _svd(X[tr] - mu)
    return (X - mu) @ Vt[:min(k, len(s))].T


def _zs(tr, te):
    m, s = tr.mean(0), tr.std(0) + 1e-8
    return (tr - m) / s, (te - m) / s


def _svd(X):
    """SVD with a fallback: LAPACK's divide-and-conquer driver can fail to converge on an exactly rank-deficient matrix (MEASURED on a permuted block); then a 1e-10 jitter of fixed seed, which moves nothing at the 1e-8 level."""
    try:
        return np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return np.linalg.svd(X + 1e-10 * np.random.default_rng(0).normal(size=X.shape), full_matrices=False)


def _path(Xs, Y, Xte_s, alphas):
    ym = Y.mean(0)
    U, s, Vt = _svd(Xs)
    UtY = U.T @ (Y - ym)
    XV = Xte_s @ Vt.T
    return np.stack([XV @ ((s / (s * s + a))[:, None] * UtY) + ym for a in alphas])      # [A, nte, T]


def ridge_fold(Xtr, Ytr, cl_tr, Xte, alphas=ALPHAS):
    """Predictions [nte, T]: per target the alpha with the smallest sum of squared errors over 3 inner groups of clips; fit on all of the training rows. Rows of Ytr must be finite."""
    g = inner_groups(cl_tr)
    sse = np.zeros((len(alphas), Ytr.shape[1]))
    for k in range(3):
        a, b = g != k, g == k
        if a.sum() < 5 or b.sum() < 2:
            continue
        Xa, Xb = _zs(Xtr[a], Xtr[b])
        sse += ((_path(Xa, Ytr[a], Xb, alphas) - Ytr[b][None]) ** 2).sum(1)
    best = sse.argmin(0)
    Xa, Xb = _zs(Xtr, Xte)
    P = _path(Xa, Ytr, Xb, alphas)
    return P[best, :, np.arange(Ytr.shape[1])].T


# ------------------------------------------------------------------------------------------------ the reader object
class Reader:
    """Everything of one checkpoint's read that does not depend on the feature set. `d`: dict with ci [N], clips [nc], plan [N,30,2], gt [N,30,2], ego [N,33], nav [N,K], trunk [N,Dh] and optional blocks."""

    def __init__(self, d, B=B_BOOT, ncomp=None, alphas=ALPHAS, seed=0):
        self.ci = np.asarray(d["ci"]).astype(int)
        self.clips = [str(c) for c in d["clips"]]
        self.nc, self.N = len(self.clips), len(self.ci)
        self.ncomp, self.alphas = (ncomp or NCOMP), alphas
        self.fclip = fold_of(self.clips)
        self.fold = self.fclip[self.ci]
        plan, gt = np.asarray(d["plan"], np.float64), np.asarray(d["gt"], np.float64)
        self.y = targets(plan, gt)
        self.fin = np.isfinite(self.y)
        ego = np.nan_to_num(np.asarray(d["ego"], np.float64))
        nav = np.nan_to_num(np.asarray(d["nav"], np.float64))
        self.raw0 = np.concatenate([ego, np.nan_to_num(plan_features(plan)), nav], 1)
        self.speed = ego[:, 10]                                   # ego speed at the tick (history layout: v[t-10..t], a[...], yaw rate[...])
        self.band = speed_bands(self.ci, self.speed, self.nc)
        self.blocks = {"trunk": [np.asarray(d["trunk"], np.float64)]}
        for name, keys in (("enc", ENC_KEYS), ("imag", IMAG_KEYS)):
            if all(k in d for k in keys):
                self.blocks[name] = [np.asarray(d[k], np.float64) for k in keys]
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(self.nc, np.full(self.nc, 1.0 / self.nc), size=B).astype(np.float64)
        self.Wall = np.vstack([np.ones((1, self.nc)), self.W])
        self.scores = {}                                          # block -> [fold][N, k]
        self._sst()

    def _sst(self):
        sst = np.zeros((self.nc, 6))
        for f in range(5):
            tr = self.fold != f
            for t in range(6):
                m = tr & self.fin[:, t]
                mu = self.y[m, t].mean() if m.any() else 0.0
                te = (~tr) & self.fin[:, t]
                sst[:, t] += np.bincount(self.ci[te], weights=(self.y[te, t] - mu) ** 2, minlength=self.nc)
        self.sst = sst

    def add_block(self, name, arrays):
        """A block of one or more arrays, each with its own per-fold PCA (64 components), scores concatenated."""
        per = []
        for f in range(5):
            tr = self.fold != f
            per.append(np.concatenate([pca_scores(a, tr, self.ncomp) for a in arrays], 1) if tr.sum() > 5 else np.zeros((self.N, 1)))
        self.scores[name] = per
        self.blocks.setdefault(name, arrays)

    def block_scores(self, name):
        if name not in self.scores:
            self.add_block(name, self.blocks[name])
        return self.scores[name]

    def oof_sse(self, parts):
        """parts: [(block name, src or None), ...]. Out-of-fold squared error per clip, [nc, 6]. The raw part (ego, plan, nav) is always in; a src row map permutes that block's scores."""
        sse = np.zeros((self.nc, 6))
        sc = [(self.block_scores(n), s) for n, s in parts]
        groups = {}
        for t in range(6):
            groups.setdefault(self.fin[:, t].tobytes(), []).append(t)
        for f in range(5):
            tr, te = self.fold != f, self.fold == f
            if te.sum() == 0 or tr.sum() < 20:
                continue
            X = np.concatenate([self.raw0] + [(S[f] if s is None else S[f][s]) for S, s in sc], 1)
            for ts in groups.values():
                m = self.fin[:, ts[0]]
                a, b = tr & m, te & m
                if a.sum() < 20 or b.sum() == 0:
                    continue
                P = ridge_fold(X[a], self.y[a][:, ts], self.ci[a], X[b], self.alphas)
                e = (self.y[b][:, ts] - P) ** 2
                for j, t in enumerate(ts):
                    sse[:, t] += np.bincount(self.ci[b], weights=e[:, j], minlength=self.nc)
        return sse

    def fam_r2(self, sse, full_only=False):
        """{fam: array of R2 over [full data, B resamples]} (or the full-data value alone)."""
        Wm = self.Wall[:1] if full_only else self.Wall
        r2 = 1.0 - (Wm @ sse) / (Wm @ self.sst)
        return {f: r2[:, list(i)].mean(1) for f, i in FAM.items()}

    def contrast(self, sseA, sseB, full_only=False):
        """R2(B) - R2(A) per family: value and the 95 % clip-cluster bootstrap interval (full_only: the value alone, for the permutations)."""
        a, b = self.fam_r2(sseA, full_only), self.fam_r2(sseB, full_only)
        out = {}
        for f in FAMS:
            c = b[f] - a[f]
            out[f] = {"value": float(c[0])} if full_only else {"value": float(c[0]), "ci": [float(np.percentile(c[1:], 2.5)), float(np.percentile(c[1:], 97.5))], "r2_a": float(a[f][0]), "r2_b": float(b[f][0])}
        return out


# ------------------------------------------------------------------------------------------------ planted blocks (pure)
def plant_block(y, r2, seed=0, width=NCOMP):
    """A [N, width] block that carries the residual: one column per target, c_k = sqrt(r2) z(y_k) + sqrt(1 - r2) e_k with e_k exactly orthogonal to [1, z(y_k)] and unit variance, so that column k alone reads
    target k at R2 = r2 on these rows (closed form); the other columns are noise. Rows where a target is missing carry noise in that column."""
    rng = np.random.default_rng(seed)
    N, T = y.shape
    Z = rng.normal(size=(N, width))
    for k in range(T):
        m = np.isfinite(y[:, k])
        g = np.zeros(N)
        g[m] = (y[m, k] - y[m, k].mean()) / (y[m, k].std() + 1e-12)
        e = rng.normal(size=N)
        A = np.stack([np.ones(m.sum()), g[m]], 1)
        e[m] = e[m] - A @ np.linalg.lstsq(A, e[m], rcond=None)[0]
        e[m] /= e[m].std() + 1e-12
        Z[m, k] = np.sqrt(r2) * g[m] + np.sqrt(1.0 - r2) * e[m]
    return Z


# ------------------------------------------------------------------------------------------------ the rule, the controls, the names (pure functions)
def present_rule(value, lower, perm_values):
    """Card section 3: lower bound above 0 AND value above the 95th percentile of the permutations."""
    return bool(lower > 0 and value > np.percentile(np.asarray(perm_values, np.float64), 95))


def present_all(per_base):
    """per_base {base: {fam: bool}} -> present on LON or LAT, on every base (it needs both bases)."""
    bases = list(per_base)
    return bool(bases) and any(all(per_base[b][f] for b in bases) for f in FAMS)


def name_of(controls_ok, pres_E, pres_I):
    """Section 5, first matching. pres_E / pres_I: {base: {fam: bool}}."""
    if not controls_ok:
        return NAMES[0]
    if present_all(pres_I):
        return NAMES[1]
    if present_all(pres_E):
        return NAMES[2]
    return NAMES[3]


def control1_ok(maxdiff, bases=BASES, tol=C1_TOL):
    """maxdiff {base: max |plan here - banked plan| in m over the shared windows (None = no shared window)}; every base must be finite and <= tol."""
    return all((maxdiff.get(b) is not None) and np.isfinite(maxdiff[b]) and maxdiff[b] <= tol for b in bases)


def control2_ok(perm_means, tol=PERM_MEAN_MAX):
    """perm_means {base: {'E': {fam: mean}, 'I': {fam: mean}}}: every mean permuted contrast <= +0.005 (E and I, LON and LAT, both bases)."""
    vals = [perm_means[b][c][f] for b in perm_means for c in ("E", "I") for f in FAMS]
    return bool(vals) and all(np.isfinite(v) and v <= tol for v in vals)


def control3_ok(oracle_present):
    """oracle_present {base: {fam: bool}}: the planted oracle block (R2 0.30) is found on both bases, on LON and on LAT."""
    return bool(oracle_present) and all(oracle_present[b][f] for b in oracle_present for f in FAMS)


def control4_ok(sha_ok, nofuture_ok):
    return bool(sha_ok) and bool(nofuture_ok)


def controls_ok(c1, c2, c3, c4):
    return bool(c1 and c2 and c3 and c4)


def detection_limit(found_by_level, levels=DET_LEVELS):
    """found_by_level {level: {base: bool}} -> the smallest planted R2 found on every base, or None (above the largest level)."""
    for r in sorted(levels):
        if r in found_by_level and found_by_level[r] and all(found_by_level[r].values()):
            return r
    return None


# ------------------------------------------------------------------------------------------------ per-checkpoint reads
def _perm_list(R, nperm):
    return [perm_src(R.ci, R.band, R.nc, p) for p in range(nperm)]


def rule_block(R, sse_base, parts_base, block, srcs, sse_full=None, extra_parts=()):
    """Contrast `block` added to `parts_base` (real) and its permutations. Returns {fam: {value, ci, perm_p95, perm_mean, perm_values, present}}."""
    if sse_full is None:
        sse_full = R.oof_sse(list(parts_base) + [(block, None)] + list(extra_parts))
    real = R.contrast(sse_base, sse_full)
    pv = {f: [] for f in FAMS}
    for s in srcs:
        sp = R.oof_sse(list(parts_base) + [(block, s)] + list(extra_parts))
        c = R.contrast(sse_base, sp, full_only=True)
        for f in FAMS:
            pv[f].append(c[f]["value"])
    out = {}
    for f in FAMS:
        r = real[f]
        out[f] = {"value": r["value"], "ci": r["ci"], "r2_base": r["r2_a"], "r2_full": r["r2_b"], "perm_p95": float(np.percentile(pv[f], 95)) if pv[f] else None,
                  "perm_mean": float(np.mean(pv[f])) if pv[f] else None, "perm_values": [float(x) for x in pv[f]],
                  "present": present_rule(r["value"], r["ci"][0], pv[f]) if pv[f] else False}
    return out, sse_full


def read_planted(R, r2, srcs, seed=0):
    """A planted block (R2 r2 per target) added to F0 only; the rule of section 3 on it."""
    name = f"plant_{r2}"
    R.add_block(name, [plant_block(R.y, r2, seed=seed)])
    sse0 = R.oof_sse([("trunk", None)])
    res, _ = rule_block(R, sse0, [("trunk", None)], name, srcs)
    return res


def read_checkpoint(d, nperm=NPERM, B=B_BOOT, with_detect=True, with_ei=True, log=print, levels=DET_LEVELS):
    """One checkpoint: E and I (when the dump has the blocks), the oracle, the detection levels. Returns a dict (numbers)."""
    t0 = time.time()
    R = Reader(d, B=B)
    srcs = _perm_list(R, nperm)
    out = {"n_windows": R.N, "n_clips": R.nc, "band_clips": [int((R.band == b).sum()) for b in range(3)], "n_perm": nperm, "B": B, "targets": list(TARGETS)}
    sse0 = R.oof_sse([("trunk", None)])
    out["F0"] = {f: float(v[0]) for f, v in R.fam_r2(sse0, True).items()}
    if with_ei and "enc" in R.blocks and "imag" in R.blocks:
        out["E"], sse1 = rule_block(R, sse0, [("trunk", None)], "enc", srcs)
        log(f"  E done {time.time() - t0:.0f}s")
        out["I"], _ = rule_block(R, sse1, [("trunk", None), ("enc", None)], "imag", srcs)
        log(f"  I done {time.time() - t0:.0f}s")
    if with_detect:
        out["oracle"] = read_planted(R, ORACLE_R2, srcs, seed=3)
        out["detect"] = {str(r): read_planted(R, r, srcs, seed=4) for r in levels}
        log(f"  planted done {time.time() - t0:.0f}s")
    return out


# ------------------------------------------------------------------------------------------------ control 1
def banked_diff(plan, ci, t0, banked_plan, banked_ci, banked_t0):
    """max |plan - banked| over the (clip index, t0) pairs both hold; returns (max abs diff or None, n shared). Clip index = position in the eval-141 join order."""
    key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(banked_ci, banked_t0))}
    pairs = [(i, key[(int(c), int(t))]) for i, (c, t) in enumerate(zip(ci, t0)) if (int(c), int(t)) in key]
    if not pairs:
        return None, 0
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    return float(np.abs(np.asarray(plan)[a] - np.asarray(banked_plan)[b]).max()), len(pairs)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_dump(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    for k in ("clips",):
        d[k] = [str(x) for x in d[k]]
    return d


def cmd_control1(feat_dir, out, banked):
    z = np.load(banked, allow_pickle=False)
    res = {"tol_m": C1_TOL, "banked": os.path.basename(banked), "banked_sha256": sha256_file(banked), "arms": {}}
    for arm in BASES + BESIDE:
        p = f"{feat_dir}/FEAT_{arm}.npz"
        if not os.path.isfile(p):
            continue
        d = load_dump(p)
        # clip index of the dump = position in the eval-141 join order; carried in d['join_ci']
        diff, n = banked_diff(d["plan"], d["join_ci"], d["t0"], z[f"{arm}.plan"], z[f"{arm}.ci"], z[f"{arm}.t0"])
        res["arms"][arm] = {"max_abs_diff_m": diff, "n_shared_windows": n, "PASS": bool(diff is not None and diff <= C1_TOL)}
    res["maxdiff"] = {a: v["max_abs_diff_m"] for a, v in res["arms"].items()}
    res["PASS"] = control1_ok(res["maxdiff"])
    json.dump(res, open(f"{out}/CONTROL1_A191.json", "w"), indent=1)
    print("control 1", json.dumps({a: (v["max_abs_diff_m"], v["n_shared_windows"]) for a, v in res["arms"].items()}), "PASS", res["PASS"], flush=True)
    return 0 if res["PASS"] else 3


# ------------------------------------------------------------------------------------------------ the whole read
def redact(o, keep=()):
    """Rehearsal: every float of the card's own data becomes a finite flag; booleans, ints and strings stay."""
    if isinstance(o, dict):
        return {k: (v if k in keep else redact(v, keep)) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [redact(v, keep) for v in o]
    if isinstance(o, float):
        return "finite" if np.isfinite(o) else "NOT-FINITE"
    return o


def redact_hide(o):
    """The same, and every flag (the `present` booleans) hidden as well: a rehearsal shows no sign of the card's own E / I result."""
    if isinstance(o, dict):
        return {k: redact_hide(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [redact_hide(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return "hidden"
    if isinstance(o, float):
        return "finite" if np.isfinite(o) else "NOT-FINITE"
    return o


def assemble(reads, c1, nofuture_ok, sha_ok, extra=None):
    """reads {arm: read_checkpoint output}; returns the result dict with the controls and ONE name."""
    bases = [b for b in BASES if b in reads]
    pres = {c: {b: {f: bool(reads[b][c][f]["present"]) for f in FAMS} for b in bases} for c in ("E", "I")}
    pm = {b: {c: {f: reads[b][c][f]["perm_mean"] for f in FAMS} for c in ("E", "I")} for b in bases}
    orp = {b: {f: bool(reads[b]["oracle"][f]["present"]) for f in FAMS} for b in bases}
    found = {r: {b: any(reads[b]["detect"][str(r)][f]["present"] for f in FAMS) for b in bases} for r in DET_LEVELS}
    c1ok, c2ok, c3ok, c4ok = bool(c1), control2_ok(pm), control3_ok(orp), control4_ok(sha_ok, nofuture_ok)
    ok = controls_ok(c1ok, c2ok, c3ok, c4ok)
    res = {"card": "ADD191", "tier": "T0 diagnostic (logged frames, tick 0 of the T1-kin settings), never driving performance",
           "estimator": "episode-cluster bootstrap over the clips of eval-141 (B %d), 95 %% interval; out-of-fold ridge by clip (5 folds); permutation null = block exchanged between clips of the same speed band (%d). "
                        "Says what the state carries about the planner's residual on these windows; a present contrast says information exists, not that training will use it." % (next(iter(reads.values()))["B"], next(iter(reads.values()))["n_perm"]),
           "controls": {"1_plan_equals_banked": c1ok, "2_permuted_mean_le_0.005": c2ok, "3_oracle_found_both_bases": c3ok, "4_sha_and_no_future": c4ok, "4a_sha": bool(sha_ok), "4b_no_future": bool(nofuture_ok)},
           "controls_ok": ok, "present_E": pres["E"], "present_I": pres["I"], "perm_means": pm, "oracle_present": orp,
           "detection_limit_found": {str(r): found[r] for r in DET_LEVELS}, "DETECTION_LIMIT_WMHEAD": detection_limit(found), "NAME": name_of(ok, pres["E"], pres["I"]),
           "bases": {b: reads[b] for b in bases}, "beside": {a: reads[a] for a in reads if a not in BASES}}
    if extra:
        res.update(extra)
    return res


def cmd_read(feat_dir, out, nperm, B, do_redact, mode):
    os.makedirs(out, exist_ok=True)
    reads = {}
    arms = BASES + (BESIDE if mode == "read" else ())
    for arm in arms:
        p = f"{feat_dir}/FEAT_{arm}.npz"
        if not os.path.isfile(p):
            if arm in BASES:
                raise SystemExit(f"STOP missing {p}")
            continue
        print(f"[read {arm}]", flush=True)
        t = time.time()
        reads[arm] = read_checkpoint(load_dump(p), nperm=nperm, B=B, with_detect=arm in BASES, with_ei=(mode == "read"))
        print(f"[read {arm}] {time.time() - t:.0f}s", flush=True)
    if mode == "detect":
        found = {r: {b: any(reads[b]["detect"][str(r)][f]["present"] for f in FAMS) for b in BASES} for r in DET_LEVELS}
        orp = {b: {f: bool(reads[b]["oracle"][f]["present"]) for f in FAMS} for b in BASES}
        res = {"card": "ADD191", "object": "planted blocks on F0 only (no encoded or imagined state is read)", "n_perm": nperm, "B": B, "DETECTION_LIMIT_WMHEAD": detection_limit(found),
               "found_by_level": {str(r): found[r] for r in DET_LEVELS}, "oracle_found": orp, "control3_ok": control3_ok(orp), "bases": {b: reads[b] for b in BASES}}
        for b in BASES:
            for k in ("oracle",):
                for f in FAMS:
                    reads[b][k][f].pop("perm_values", None)
            for r in DET_LEVELS:
                for f in FAMS:
                    reads[b]["detect"][str(r)][f].pop("perm_values", None)
        json.dump(res, open(f"{out}/DETECT_A191.json", "w"), indent=1)
        print("DETECTION_LIMIT_WMHEAD", res["DETECTION_LIMIT_WMHEAD"], "found", json.dumps(res["found_by_level"]), "oracle", json.dumps(orp), flush=True)
        return 0
    c1p, sfp = f"{out}/CONTROL1_A191.json", f"{out}/SELFTEST_A191.json"
    c1 = json.load(open(c1p))["PASS"] if os.path.isfile(c1p) else False
    st = json.load(open(sfp)) if os.path.isfile(sfp) else {}
    sha_ok = all(str(load_dump(f"{feat_dir}/FEAT_{b}.npz")["ckpt_sha256"]) == CKPT_SHA[b] for b in BASES if b in CKPT_SHA)
    nofut = bool(st.get("no_future_PASS")) and bool(st.get("act_PASS"))
    for a in reads:
        for c in ("E", "I", "oracle"):
            for f in FAMS:
                if c in reads[a]:
                    reads[a][c][f].pop("perm_values", None)
        for r in list(reads[a].get("detect", {})):
            for f in FAMS:
                reads[a]["detect"][r][f].pop("perm_values", None)
    res = assemble(reads, c1, nofut, sha_ok, extra={"selftest": st})
    if do_redact:
        for k in ("present_E", "present_I", "perm_means"):
            res[k] = "redacted"
        for grp in ("bases", "beside"):
            for arm, r in res[grp].items():
                for k in ("E", "I", "F0"):
                    if k in r:
                        r[k] = redact_hide(r[k])
        res["NAME"] = "REDACTED-REHEARSAL"
        res["note"] = "rehearsal: every number and flag of the card's own contrasts E and I (and F0, their null, their presence) replaced by a finite flag or removed; controls, oracle and planted blocks are shown"
    json.dump(res, open(f"{out}/RESULT_A191.json", "w"), indent=1)
    print("NAME", res["NAME"], json.dumps(res["controls"]), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--control1", action="store_true"); ap.add_argument("--detect", action="store_true"); ap.add_argument("--read", action="store_true")
    ap.add_argument("--feat-dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--banked", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "BANKED_PLANS_A191.npz"))
    ap.add_argument("--boot", type=int, default=B_BOOT); ap.add_argument("--nperm", type=int, default=NPERM); ap.add_argument("--redact", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.control1:
        return cmd_control1(a.feat_dir, a.out, a.banked)
    if a.detect:
        return cmd_read(a.feat_dir, a.out, a.nperm, a.boot, a.redact, "detect")
    if a.read:
        return cmd_read(a.feat_dir, a.out, a.nperm, a.boot, a.redact, "read")
    ap.print_help(); return 2


if __name__ == "__main__":
    sys.exit(main())
