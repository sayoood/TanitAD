#!/usr/bin/env python3
"""headread.py -- the trained auxiliary head's OWN read (PREREG ADD174 AM4 section 5). CPU only, T0, zero training.

  extract RUN                one extraction -> OUT/<RUN>/states.npz  (RUN = AXRK_s0 | AXRK_s1 | AXRK4_s0 | AXRK4_s1)
  read    RUN                the head's R^2 on the near-bin imagined states + controls (a)-(d) -> OUT/<RUN>/HEADREAD_<RUN>.json
  all     RUN                extract then read

What is read: the trained `wm.aux_heads.<l-1>` (Linear(128,3); output 1 = gap / 30) of the UNSTRIPPED checkpoint, applied to
  * the IMAGINED states of the readers' form (ADD155 `wua_extract.rollouts`, context 1, logged actions, condition `base`, anchors 10, 12, ..)
    at L1 k10 and L2 k5 (the A3 cells, both h = 2.0 s), against the eval-141 lead gap at the frame the state targets (anchor t + k * stride),
    NEAR bin only (lead gap in [0, 30) m, the labels of `wua_near.py`).
The R^2 is 1 - SSE / SST about the cell's own label mean (SSE on gap in metres = 30 x head output). Interval: clip-cluster bootstrap, B 2,000
(weights = ADD155's `wua_a1.boot_w`: multinomial over the 141 clips, rng seed 0), the ratio form 1 - (W @ sse_clip) / (W @ sst_clip) with the weighted mean inside SST.
The model input is vision tokens only; the labels are privileged (ego / agent boxes) and are used only to score.
The stripped checkpoint is loaded through the PINNED reader tree exactly as A3 does (so the states are the A3 states); the heads come from the unstripped
checkpoint; every non-head tensor of the two is checked bit-equal (i1)."""
import hashlib, json, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("HR_OUT", HERE + "/out")
WUA = "F:/TanitAD-scratch/v8proof/wua"
RUNS = "C:/Users/Admin/v8proof_runs"
NEAR_LABELS = "C:/Users/Admin/v8proof_reads/near_labels/near/WUA_LABELS.npz"
A3_DIR = "C:/Users/Admin/v8proof_reads/anticopy"           # <RUN>/imag_near/imag/RESULT_IMAG_s<P>.json
PIN = {"wua_extract.py": "039181c1aba46deb35404024068cf3406193696f43a0caf431302dd94388898d", "wua_imag.py": "1d2dd8027dbb407cb07cb6f9eb0b5e4ed7234410fd243a0b6538bc639608d978",
       "wua_a1.py": "3ca2befb1f09ca3b19d9a555233308433ce330fa52ff2578e319429b3f12b0d8", "wua_labels.py": "1523d7c858c66c3d5f9caee69a8a9aec0721de8bf0366a8a128da14cd9a70afb"}
PSEUDO = {"AXRK_s0": 9009, "AXRK_s1": 9010, "AX1_s0": 9011, "AX1_s1": 9012, "AXRK4_s0": 9013, "AXRK4_s1": 9014}
CELLS = ((1, 10), (2, 5))                                   # (level, k): both h = 10 level-1 frames = 2.0 s
STRIDE = {1: 1, 2: 2, 3: 4}
B_BOOT = 2000
NEAR_LO, NEAR_HI = 0.0, 30.0
GAP_SCALE = 30.0
N_PERM = 200


# ------------------------------------------------------------------ pure estimator (unit-tested)
def boot_w(nclip, seed=0, b=B_BOOT):
    """identical to wua_a1.boot_w (a test asserts it)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(nclip, np.full(nclip, 1.0 / nclip), size=b).astype(np.float64)


def head_gap(Wt, bias, Z):
    """the head's gap read in metres: 30 x output 1 of Linear(128, 3)."""
    return GAP_SCALE * (np.asarray(Z, np.float64) @ np.asarray(Wt, np.float64)[1] + float(np.asarray(bias, np.float64)[1]))


def r2_cluster(y, p, cc, nc, W):
    """R^2 = 1 - SSE / SST about the label mean; point + clip-cluster bootstrap [2.5, 97.5] over weights W [B, nc]."""
    y = np.asarray(y, np.float64); p = np.asarray(p, np.float64); cc = np.asarray(cc, int)
    S = lambda v: np.bincount(cc, weights=v, minlength=nc)
    n, sy, syy, sse = S(np.ones(len(y))), S(y), S(y * y), S((y - p) ** 2)
    pt = 1.0 - sse.sum() / (syy.sum() - sy.sum() ** 2 / n.sum())
    wn, wsy = W @ n, W @ sy
    sst = W @ syy - wsy ** 2 / wn
    r = 1.0 - (W @ sse) / sst
    lo, hi = np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)
    return {"r2": float(pt), "ci": [float(lo), float(hi)], "n": int(len(y)), "n_clips": int(len(np.unique(cc))), "sse_per_row": float(sse.sum() / n.sum()),
            "sst_per_row": float((syy.sum() - sy.sum() ** 2 / n.sum()) / n.sum())}


def r2_delta_cluster(y, p1, p2, cc, nc, W):
    """R^2(p1) - R^2(p2) on the same rows and the same bootstrap draws (paired)."""
    y = np.asarray(y, np.float64); cc = np.asarray(cc, int)
    S = lambda v: np.bincount(cc, weights=v, minlength=nc)
    n, sy, syy = S(np.ones(len(y))), S(y), S(y * y)
    e1, e2 = S((y - np.asarray(p1, np.float64)) ** 2), S((y - np.asarray(p2, np.float64)) ** 2)
    sst0 = syy.sum() - sy.sum() ** 2 / n.sum()
    sst = W @ syy - (W @ sy) ** 2 / (W @ n)
    d = (W @ e2 - W @ e1) / sst
    return {"delta_r2": float((e2.sum() - e1.sum()) / sst0), "ci": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}


def select_cell(E, Y, names, lv, k):
    """the A3 selection (wua_imag.py): anchors whose rolled state is finite and whose TARGET frame (anchor t + k x stride) exists and carries a NEAR lead gap.
    Returns (rows into the anchor arrays, target frame rows, labels y, clip ids)."""
    ig = names.index("lead_gap")
    key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(E["clip_idx"], E["t"]))}
    ac, at = E["anc_clip"].astype(int), E["anc_t"].astype(int)
    h = k * STRIDE[lv]
    Zr = E[f"roll_L{lv}k{k}"]
    fut = np.array([key.get((c, t + h), -1) for c, t in zip(ac, at)])
    ok = (fut >= 0) & np.isfinite(Zr).all(1)
    y = np.full(len(ac), np.nan)
    y[ok] = Y[fut[ok], ig]
    ok &= np.isfinite(y) & (y >= NEAR_LO) & (y < NEAR_HI)
    return np.where(ok)[0], fut[ok], y[ok], ac[ok]


def read_cells(E, Y, names, heads, W, nc, perturb=None):
    """per cell: head R^2 on IMAGINED states (decisive), on ENCODED true-future states (control a), on the COPY (encoded start state), all against the same labels.
    `perturb` is a test hook: a callable (name, Z) -> Z applied to the state matrix before the head."""
    out = {}
    for lv, k in CELLS:
        Wt, bias = heads[lv]
        rows, fut, y, cc = select_cell(E, Y, names, lv, k)
        ac, at = E["anc_clip"].astype(int), E["anc_t"].astype(int)
        key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(E["clip_idx"], E["t"]))}
        i0 = np.array([key[(int(ac[r]), int(at[r]))] for r in rows])
        Zi = E[f"roll_L{lv}k{k}"][rows]
        Ze = E[f"L{lv}"][fut]
        Zc = E[f"L{lv}"][i0]
        if perturb:
            Zi, Ze, Zc = perturb("imag", Zi), perturb("enc_future", Ze), perturb("copy", Zc)
        pi, pe, pc = head_gap(Wt, bias, Zi), head_gap(Wt, bias, Ze), head_gap(Wt, bias, Zc)
        out[f"L{lv}|k{k}"] = {"imag": r2_cluster(y, pi, cc, nc, W), "enc_true_future": r2_cluster(y, pe, cc, nc, W), "copy_start": r2_cluster(y, pc, cc, nc, W),
                              "imag_minus_copy": r2_delta_cluster(y, pi, pc, cc, nc, W),                       # beside: does the head read the imagined state better than the encoded START state?
                              "pearson_r": {"imag": float(np.corrcoef(y, pi)[0, 1]), "enc_true_future": float(np.corrcoef(y, pe)[0, 1]), "copy_start": float(np.corrcoef(y, pc)[0, 1])},
                              "mean_pred_imag_m": float(pi.mean()), "mean_label_m": float(y.mean())}
    return out


# ------------------------------------------------------------------ controls (each returns a record with a bool `pass`; each has a regression arm in the tests)
def ctl_a_encoded(cell_rec):
    """(a) the head on ENCODED true-future states reproduces its training-time fit direction: point R^2 > 0 (the near gap is linearly readable from the encoded state)."""
    return {"control": "a", "r2": cell_rec["enc_true_future"]["r2"], "ci": cell_rec["enc_true_future"]["ci"], "pass": bool(cell_rec["enc_true_future"]["r2"] > 0.0)}


def ctl_b_null(y, p, cc, nc, W, seed=12345, n_perm=N_PERM, shuffle=True):
    """(b) shuffled-label null: the cell's labels permuted across its rows (clip membership kept), the same estimator. Reads
    `interval_contains_0` (the card's wording), `no_positive_from_noise` (lower bound <= 0: the estimator never manufactures a positive) and the permutation spread."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y)) if shuffle else np.arange(len(y))              # shuffle=False is the deliberate-regression arm (must read red)
    rec = r2_cluster(np.asarray(y)[perm], p, cc, nc, W)
    pts = []
    for _ in range(n_perm):
        pts.append(r2_cluster(np.asarray(y)[rng.permutation(len(y))], p, cc, nc, W[:2])["r2"])
    lo, hi = rec["ci"]
    return {"control": "b", "r2_shuffled": rec["r2"], "ci": rec["ci"], "interval_contains_0": bool(lo <= 0.0 <= hi), "no_positive_from_noise": bool(lo <= 0.0),
            "perm_r2_max": float(np.max(pts)), "perm_r2_p97_5": float(np.percentile(pts, 97.5)), "n_perm": n_perm, "pass": bool(lo <= 0.0)}


def ctl_c_zero(heads, E, Y, names, W, nc, mutate=None):
    """(c) mutation: the head's WEIGHTS replaced by zeros (bias kept): the prediction is a constant, R^2 = -(bias - mean)^2 / var <= 0 on every cell."""
    z = {lv: (np.zeros_like(h[0]), h[1]) for lv, h in heads.items()} if mutate is None else mutate(heads)       # mutate = a mutation that does not zero the weights is the regression arm
    c = read_cells(E, Y, names, z, W, nc)
    r = {k: v["imag"]["r2"] for k, v in c.items()}
    return {"control": "c", "r2_zero_weights": r, "pass": bool(all(v <= 0.0 for v in r.values()))}


def ctl_d_clips(E, Y, names, a3_cells=None):
    """(d) the clip list equals A3's near-bin clips exactly: per cell, (n, n_clips) equal the A3 near cell's (RESULT_IMAG_near) and the cell's clip set is a subset of the near-label
    clips (a clip with >= 1 finite near lead_gap frame). a3_cells = {cell: {"n", "n_clips"}} (None = not available = not passed)."""
    ig = names.index("lead_gap")
    g = Y[:, ig]
    near_clips = sorted(set(E["clip_idx"][np.isfinite(g) & (g >= NEAR_LO) & (g < NEAR_HI)].astype(int).tolist()))
    rec = {"control": "d", "near_label_frames": int((np.isfinite(g) & (g >= NEAR_LO) & (g < NEAR_HI)).sum()), "near_label_clips": len(near_clips), "cells": {}}
    ok = a3_cells is not None
    for lv, k in CELLS:
        rows, fut, y, cc = select_cell(E, Y, names, lv, k)
        mine = sorted(set(cc.tolist()))
        c = {"n": int(len(y)), "n_clips": len(mine), "clip_list_sha256": hashlib.sha256(json.dumps(mine).encode()).hexdigest(), "subset_of_near_label_clips": set(mine) <= set(near_clips)}
        if a3_cells is not None and f"L{lv}|k{k}" in a3_cells:
            a = a3_cells[f"L{lv}|k{k}"]
            c.update({"a3_n": a["n"], "a3_n_clips": a["n_clips"], "equal": bool(a["n"] == c["n"] and a["n_clips"] == c["n_clips"])})
            ok &= c["equal"] and c["subset_of_near_label_clips"]
        else:
            ok = False
        rec["cells"][f"L{lv}|k{k}"] = c
    rec["pass"] = bool(ok)
    return rec


def decide(cells):
    """the card's rule: the head IMAGINES at a base when the lower bound of its imagined R^2 is > 0 at BOTH cells (L1 k10 and L2 k5)."""
    lbs = {k: v["imag"]["ci"][0] for k, v in cells.items()}
    return {"lower_bounds": lbs, "imagines": bool(all(v > 0.0 for v in lbs.values()))}


# ------------------------------------------------------------------ I/O
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def paths(run):
    d = f"{RUNS}/{run}"
    return {"full": f"{d}/train/ckpt_last.pt", "stripped": f"{d}/stripped/ckpt_stripped.pt", "record": f"{d}/RUN_RECORD.json"}


def check_pins():
    for f, want in PIN.items():
        got = sha(f"{WUA}/{f}")
        assert got == want, ("frozen reader changed", f, got, want)


def load_heads(full_ckpt):
    import torch
    ck = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    heads = {lv: (sd[f"wm.aux_heads.{lv - 1}.weight"].float().numpy(), sd[f"wm.aux_heads.{lv - 1}.bias"].float().numpy()) for lv in (1, 2, 3)}
    return heads, sd


def i1_check(sd_full, stripped_ckpt):
    """every non-head tensor of the unstripped checkpoint equals the stripped one bit for bit (so the states from the pinned load ARE the trained model's)."""
    import torch
    ck = torch.load(stripped_ckpt, map_location="cpu", weights_only=False)["model"]
    rest = {k: v for k, v in sd_full.items() if not k.startswith("wm.aux_heads.")}
    assert set(rest) == set(ck), ("key sets differ", sorted(set(rest) ^ set(ck))[:6])
    bad = [k for k in rest if not torch.equal(rest[k], ck[k])]
    return {"n_tensors": len(rest), "unequal": bad, "pass": not bad}


def extract(run):
    import torch
    check_pins()
    P = PSEUDO[run]
    pp = paths(run)
    rec = json.load(open(pp["record"]))
    got_full, got_str = sha(pp["full"]), sha(pp["stripped"])
    assert got_full == rec["ckpt_sha256"], ("unstripped checkpoint sha differs from the run record (pod-verified)", got_full, rec["ckpt_sha256"])
    d = f"{OUT}/{run}"; os.makedirs(d, exist_ok=True)
    ij = f"{d}/INPUTS_{run}.json"
    json.dump({f"inputs/RH_s{P}/ckpt_last.pt": {"sha256": got_str}}, open(ij, "w"))
    sys.path.insert(0, WUA)
    import wua_extract as WX
    WX.CK[P] = pp["stripped"]; WX.INPUTS = ij
    torch.set_num_threads(int(os.environ.get("HR_THREADS", "2")))
    m, cksha = WX.load(P)
    heads, sd = load_heads(pp["full"])
    i1 = i1_check(sd, pp["stripped"])
    assert i1["pass"], i1
    wm = m.wm
    WX.OFFS = {"base": (0.0, 0.0)}                          # the pinned rollouts() unchanged, one condition (the A3 base cell); KS and everything else as ADD155
    man = [json.loads(l) for l in open(f"{WX.CACHE}/eval/manifest.jsonl")]
    clips = sorted(r["clip"] for r in man)
    lim = int(os.environ.get("HR_LIMIT", "0"))
    if lim:
        clips = clips[:lim]
    Z1, Z2, CI, TT, R1, R2, AC, AT = [], [], [], [], [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for j, c in enumerate(clips):
            dd = torch.load(f"{WX.CACHE}/eval/clips/{c}.pt", map_location="cpu", weights_only=False)
            x = dd["pool4x10"].float()[None]
            adapt = m._encode({"feats": x})[0]
            T = adapt.shape[0]
            z1 = wm.z1(adapt[None])[0]
            z2 = wm.stack.encoders[0](z1)
            Z1.append(z1.float().numpy()); Z2.append(z2.float().numpy())
            CI.append(np.full(T, j, np.int32)); TT.append(np.arange(T, dtype=np.int16))
            act_raw = torch.stack([dd["a"].float(), dd["yaw_rate"].float()], -1)
            for t in range(WX.ANCHOR0, T - 5, WX.ANCHOR_STEP):
                ro = WX.rollouts(wm, z1, act_raw, t)
                nan = np.full(z1.shape[1], np.nan, np.float32)
                v1, v2 = ro.get(("base", 1, 10)), ro.get(("base", 2, 5))
                R1.append(v1 if v1 is not None else nan); R2.append(v2 if v2 is not None else nan)
                AC.append(j); AT.append(t)
            if (j + 1) % 20 == 0:
                print(f"[headread {run}] {j + 1}/{len(clips)} {time.time() - t0:.0f}s", flush=True)
    np.savez(f"{d}/states.npz", L1=np.concatenate(Z1), L2=np.concatenate(Z2), clip_idx=np.concatenate(CI), t=np.concatenate(TT), clips=np.array(clips),
             anc_clip=np.array(AC, np.int32), anc_t=np.array(AT, np.int16), roll_L1k10=np.stack(R1).astype(np.float32), roll_L2k5=np.stack(R2).astype(np.float32))
    meta = {"run": run, "pseudo_seed": P, "ckpt_full_sha256": got_full, "ckpt_stripped_sha256": got_str, "i1": i1, "n_clips": len(clips), "n_anchors": len(AC), "seconds": round(time.time() - t0, 1),
            "tool_sha256": sha(os.path.abspath(__file__)), "states_sha256": sha(f"{d}/states.npz"), "limit": lim}
    json.dump(meta, open(f"{d}/states.json", "w"), indent=1)
    print(json.dumps(meta))
    return 0


def a3_cells_of(run):
    p = f"{A3_DIR}/{run}/imag_near/imag/RESULT_IMAG_s{PSEUDO[run]}.json"
    if not os.path.exists(p):
        return None
    r = json.load(open(p))["A3"]
    return {f"L{lv}|k{k}": {"n": r[f"L{lv}|k{k}|lead_gap"]["n"], "n_clips": r[f"L{lv}|k{k}|lead_gap"]["n_clips"], "a3_oracle_r2": r[f"L{lv}|k{k}|lead_gap"]["oracle_r2"],
                            "a3_skill": r[f"L{lv}|k{k}|lead_gap"]["skill"]} for lv, k in CELLS}


def read(run):
    check_pins()
    pp = paths(run)
    d = f"{OUT}/{run}"
    E = dict(np.load(f"{d}/states.npz"))
    meta = json.load(open(f"{d}/states.json"))
    Lb = np.load(NEAR_LABELS, allow_pickle=True)
    assert (E["clip_idx"] == Lb["clip_idx"]).all() and (E["t"] == Lb["t"]).all(), "labels not row-aligned with the extraction"
    names = [str(n) for n in Lb["names"]]; Y = Lb["Y"]
    heads, sd = load_heads(pp["full"])
    assert sha(pp["full"]) == meta["ckpt_full_sha256"]
    nc = len(E["clips"]); W = boot_w(nc)
    cells = read_cells(E, Y, names, heads, W, nc)
    a3 = a3_cells_of(run)
    res = {"instrument": "headread", "card": "ADD174 AM4 section 5", "run": run, "tier": "T0", "evidence_class": "MEASURED (ours)", "estimator": "clip-cluster bootstrap, B 2000, ratio form, weights = wua_a1.boot_w(141)",
           "bin": "near, lead gap in [0, 30) m", "cells": cells, "decision_input": decide(cells), "states": meta, "labels_sha256": sha(NEAR_LABELS), "tool_sha256": sha(os.path.abspath(__file__)), "controls": {}}
    res["controls"]["a"] = {c: ctl_a_encoded(v) for c, v in cells.items()}
    res["controls"]["b"] = {}
    res["controls"]["d"] = ctl_d_clips(E, Y, names, a3)
    for lv, k in CELLS:
        Wt, bias = heads[lv]
        rows, fut, y, cc = select_cell(E, Y, names, lv, k)
        res["controls"]["b"][f"L{lv}|k{k}"] = ctl_b_null(y, head_gap(Wt, bias, E[f"roll_L{lv}k{k}"][rows]), cc, nc, W)
    res["controls"]["c"] = ctl_c_zero(heads, E, Y, names, W, nc)
    res["beside_a3_ridge"] = a3
    res["controls_all_pass"] = bool(all(v["pass"] for v in res["controls"]["a"].values()) and all(v["pass"] for v in res["controls"]["b"].values())
                                    and res["controls"]["c"]["pass"] and res["controls"]["d"]["pass"] and meta["i1"]["pass"])
    json.dump(res, open(f"{d}/HEADREAD_{run}.json", "w"), indent=1)
    print(json.dumps({"run": run, "decision_input": res["decision_input"], "controls_all_pass": res["controls_all_pass"],
                      "imag": {k: [v["imag"]["r2"], v["imag"]["ci"]] for k, v in cells.items()}}))
    return 0


if __name__ == "__main__":
    c, run = sys.argv[1], sys.argv[2]
    if c in ("extract", "all"):
        extract(run)
    if c in ("read", "all"):
        read(run)
