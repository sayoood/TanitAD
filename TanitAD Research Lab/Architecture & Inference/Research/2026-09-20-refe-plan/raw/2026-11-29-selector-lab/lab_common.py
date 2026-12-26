"""SELECTOR LAB common: loaders (T1 navtest table via vetodiag.py head; T0 navtrain 185-log cache read directly), scene types, regret decomposition.
DESCRIPTIVE. Scene types are fixed HERE, before any result was looked at (see SELECTOR_LAB.md section 'Scene types')."""
import json, os, sys, gzip, csv, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
A = "E:/Projects/TanitAD-artifacts/"
OUT = A + "selector_lab/"
sys.path.insert(0, A + "headdiag_ds/ref")
import safehead_data as D

# ---------------- fixed scene-type definitions (pre-registered in code before results) ----------------
SPEED_BANDS = [("STOP", 0.0, 0.5), ("SLOW", 0.5, 4.0), ("MID", 4.0, 9.0), ("FAST", 9.0, 1e9)]   # ego speed at t0, m/s
CMD_NAMES = ("LEFT", "STRAIGHT", "RIGHT", "UNKNOWN")


def scene_cmdspeed(cmd, v0):
    """cmd [N,4] one-hot (left,straight,right,unknown), v0 [N] m/s -> labels like 'STRAIGHT/FAST', 'TURN/SLOW'."""
    g = np.where(cmd[:, 1] > 0.5, "STRAIGHT", np.where((cmd[:, 0] > 0.5) | (cmd[:, 2] > 0.5), "TURN", "UNKNOWN"))
    b = np.empty(len(v0), object)
    for nm, lo, hi in SPEED_BANDS:
        b[(v0 >= lo) & (v0 < hi)] = nm
    return np.array([f"{x}/{y}" for x, y in zip(g, b)])


def scene_future(hf, v0):
    """human future poses [N,8,3] (0.5 s steps, 4 s) -> FUT_HOLD (disp<=1 m), FUT_START (v0<0.5 & disp>3), FUT_TURN (|heading|>0.35 rad), FUT_MOVE (other). T1 only."""
    disp = np.hypot(hf[:, -1, 0], hf[:, -1, 1]); hd = np.abs(hf[:, -1, 2])
    out = np.where(disp <= 1.0, "FUT_HOLD", np.where((v0 < 0.5) & (disp > 3.0), "FUT_START", np.where(hd > 0.35, "FUT_TURN", "FUT_MOVE")))
    return out


def scene_crowd(nc):
    """label-derived (privileged, descriptive only): fraction of the 64 proposals with tracked NC<1: CLEAR (0), SOME (0,0.25], DENSE (>0.25)."""
    f = (nc < 1).mean(1)
    return np.where(f == 0, "CROWD_CLEAR", np.where(f <= 0.25, "CROWD_SOME", "CROWD_DENSE"))


def path_len_end(tr):
    """tr [N,64,T,3] (x,y,h) -> arc length incl. origin [N,64], end xy [N,64,2]."""
    xy = tr[..., :2]
    seg = np.diff(np.concatenate([np.zeros_like(xy[:, :, :1]), xy], 2), axis=2)
    return np.linalg.norm(seg, axis=-1).sum(-1), xy[:, :, -1]


def decompose(T, kship):
    """Per-token exact additive split of regret = best_pdms - pick_pdms.
    zero bucket: pick has nc==0 or dac==0 -> whole regret. safe pick: Shapley over (multiplier m=nc*dac, w=(5ep+5ttc+2c)/12) vs best-of-64 proposal;
    w-part split linearly into ep / ttc / c. Returns dict of [N] vectors (x1, i.e. pdms units)."""
    N = len(kship); ar = np.arange(N)
    kb = T["pdms"].argmax(1)
    pb, pp = T["pdms"][ar, kb], T["pdms"][ar, kship]
    reg = pb - pp
    unsafe = (T["nc"][ar, kship] == 0) | (T["dac"][ar, kship] == 0)
    m = T["nc"] * T["dac"]
    mb, mp = m[ar, kb], m[ar, kship]
    wk = lambda k: {"ep": 5 / 12, "ttc": 5 / 12, "c": 2 / 12}[k]
    comp = {}
    for k in ("ep", "ttc", "c"):
        comp[k] = (T[k][ar, kb] - T[k][ar, kship]) * wk(k) * (mb + mp) / 2
    w = lambda i: (5 * T["ep"][ar, i] + 5 * T["ttc"][ar, i] + 2 * T["c"][ar, i]) / 12
    mult = (mb - mp) * (w(kb) + w(kship)) / 2
    z = np.zeros(N)
    d = {"regret": reg, "kb": kb, "unsafe": unsafe,
         "zeros": np.where(unsafe, reg, z), "ep": np.where(unsafe, z, comp["ep"]), "ttc_c": np.where(unsafe, z, comp["ttc"] + comp["c"]),
         "mult": np.where(unsafe, z, mult)}
    chk = np.abs(d["zeros"] + d["ep"] + d["ttc_c"] + d["mult"] - reg).max()
    assert chk < 1e-5, chk   # T0 labels are float32 (rebuilt cache); residual <1e-7 is rounding
    return d


def sig(x):
    x = np.asarray(x, np.float32); return 1.0 / (1.0 + np.exp(-x))


def load_navtrain():
    """T0: 185-log cache, 11,813 tokens. Reads logits/pick/tr_*/props(->arc length, end xy) from the sealed index files (sha256 verified) and cmd/ego from the dump npz."""
    cp = OUT + "work/navtrain_cache.npz"
    if os.path.exists(cp):
        z = np.load(cp, allow_pickle=False); return {k: z[k] for k in z.files}
    rows = [r for r in D.read_index(A + "datascale/run1/index_185_sealed.csv") if r["split"] in D.SPLITS_NAVTRAIN]
    keys = ("tr_nc", "tr_dac", "tr_ep", "tr_ttc", "tr_c", "tr_ddc", "tr_pdms")
    out = {k: [] for k in ("token", "log")}; out.update({k: [] for k in keys}); out.update({"logits": [], "pick": [], "L": [], "endxy": [], "cmd": [], "ego": []})
    by = {}
    for r in rows: by.setdefault(r["_path"], []).append(r)
    for p, rs in by.items():
        h = D.sha256_file(p); assert h == rs[0]["sha256"], p
        z = np.load(p, allow_pickle=False); toks = [str(t) for t in z["token"]]; ix = {t: i for i, t in enumerate(toks)}
        lg = str(z["log"]); dz = np.load(p.replace("\\", "/").replace("/out/", "/dump/").replace(".npz", ".dump.npz"), allow_pickle=False); dt = {str(t): i for i, t in enumerate(dz["token"])}
        sel = [ix[r["token"]] for r in rs]; ds = [dt[r["token"]] for r in rs]
        L, E = path_len_end(z["props"][sel]); lgt = z["logits"][sel]
        assert np.array_equal(lgt, dz["logits"][ds]), "dump/out logits differ"
        out["token"] += [r["token"] for r in rs]; out["log"] += [lg] * len(rs)
        for k in keys: out[k].append(z[k][sel])
        out["logits"].append(lgt); out["pick"].append(z["pick"][sel]); out["L"].append(L); out["endxy"].append(E); out["cmd"].append(dz["cmd"][ds]); out["ego"].append(dz["ego"][ds])
    c = {k: (np.array(v) if k in ("token", "log") else np.concatenate(v)) for k, v in out.items()}
    assert len(c["token"]) == 11813 and len(set(c["log"])) == 185, (len(c["token"]), len(set(c["log"])))
    assert (D.agg32(c["logits"]).argmax(1) == c["pick"]).all(), "agg32 argmax != cached pick"
    assert np.allclose(np.hypot(c["ego"][:, 0], c["ego"][:, 1]), c["ego"][:, 6], atol=1e-3), "ego col6 is not speed"
    np.savez(cp, **c)
    return c


class Boot:
    def __init__(self, logs, n_boot=10000, seed=20260927):
        ul = sorted(set(logs)); pos = {l: i for i, l in enumerate(ul)}
        self.li = np.array([pos[l] for l in logs]); self.L = len(ul)
        self.n = np.bincount(self.li, minlength=self.L).astype(float)
        self.D = np.random.default_rng(seed).integers(0, self.L, (n_boot, self.L)); self.nD = self.n[self.D].sum(1)

    def ci(self, v, alpha=0.05):
        v = np.asarray(v, float); s = np.bincount(self.li, weights=v, minlength=self.L); m = s[self.D].sum(1) / self.nD
        return {"point": float(v.mean()), "lo": float(np.percentile(m, 100 * alpha / 2)), "hi": float(np.percentile(m, 100 * (1 - alpha / 2)))}
