"""build173_s2.py -- card ADD173 stage 2 (PREREG section 8), dev-box CPU, labels and row selection only (no token, no EGO file is read).

  python -I build173_s2.py   -> s2/out/S2_SEL.npz, S2_SEL.json (selection, counts, kL2, kO, kF)

Order: the 4,427 manifest clips with v9 lead rows, sha256(clip id) hex ascending (ADD161's rule; pool400 = positions 1-400).
Labels: leadspeed.token_labels (unedited) for the mid bin; a copy of its source with ONLY the `<= GAP_MAX_M` test replaced by an infinite cap for the far bin.
Rows (crop170.build_rows' rule, EGO finiteness asserted later on box 2): t >= 10, lead_gap finite, MID 30 <= gap < 60, FAR gap >= 60.
Selection: MID takes clips in order until 292 hold >= 1 MID row; FAR takes clips in order until 50 hold >= 1 FAR row (or the list ends).
Cap: more than 29 eligible rows -> 29 rows at indices round(linspace(0, n-1, 29)) of the t-sorted eligible rows (even in t). Both bins.
"""
import hashlib, inspect, json, os, sys
sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, "F:/TanitAD-scratch/v8proof/rulefc/leadspeed")
import leadspeed as LS  # noqa: E402  (unedited)

WK = "C:/Users/Admin/wua_work"
TW = f"{WK}/train/inputs"
OUT = "F:/TanitAD-scratch/v8proof/wua/add173/s2/out"
EVAL_MAN = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval/manifest.jsonl"
N_MID, N_FAR, CAP, H_EGO = 292, 50, 29, 10


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def far_fn():
    src = inspect.getsource(LS.token_labels)
    assert src.count("<= GAP_MAX_M") == 1
    s2 = src.replace("<= GAP_MAX_M", "<= GAP_MAX_FAR").replace("def token_labels(", "def token_labels_far(")
    ns = {"np": np, "STEP_MAX_M": LS.STEP_MAX_M, "RUN_MAX": LS.RUN_MAX, "RUN_MIN": LS.RUN_MIN, "DT": LS.DT, "GAP_MAX_M": LS.GAP_MAX_M, "GAP_MAX_FAR": float("inf")}
    exec(s2, ns)
    return ns["token_labels_far"], s2


def rows_of(z):
    r = {}
    for i, s in enumerate(z["sha12"]):
        r.setdefault(str(s), []).append(i)
    return {k: np.array(v) for k, v in r.items()}


def cap_rows(ix):
    if len(ix) <= CAP:
        return ix
    return ix[np.unique(np.round(np.linspace(0, len(ix) - 1, CAP)).astype(int))]


def eq_nan(a, b):
    return bool(a.shape == b.shape and ((a == b) | (np.isnan(a) & np.isnan(b))).all())


def main():
    os.makedirs(OUT, exist_ok=True)
    far_lbl, far_src = far_fn()
    man = [json.loads(l) for l in open(f"{TW}/manifest.jsonl")]
    z = np.load(f"{TW}/lead_train4572.npz", allow_pickle=True); R = rows_of(z)
    cand = [r for r in man if r["sha12"] in R]
    cand.sort(key=lambda r: hashlib.sha256(r["clip"].encode()).hexdigest())
    info = {"card": "ADD173", "stage": 2, "n_manifest": len(man), "n_with_lead_rows": len(cand), "cap_per_clip": CAP, "n_mid_target": N_MID, "n_far_target": N_FAR}

    def labels(r):
        T = int(r["n_frames"]); ix = R[r["sha12"]]
        _, gm, _ = LS.token_labels(z["k"][ix], z["has"][ix], z["lead"][ix], z["gap"][ix], T)
        _, gf, _ = far_lbl(z["k"][ix], z["has"][ix], z["lead"][ix], z["gap"][ix], T)
        return gm, gf

    # ---- kL2 / kO: the first 400 clips are pool400; the capped rule reproduces ADD163's per-frame lead_gap exactly
    PL = np.load(f"{WK}/pool400/labels/WUA_LABELS.npz", allow_pickle=True)
    names = [str(n) for n in PL["names"]]; yg = PL["Y"][:, names.index("lead_gap")]
    pclips = [str(c) for c in PL["clips"]]
    first400 = [r["clip"] for r in cand[:400]]
    k_o = {"pool400_clips_equal_first400_by_sha": bool(set(pclips) == set(first400)), "n": len(pclips)}
    n_eq = 0; n_fr = 0; far_le60_eq = 0
    byname = {r["clip"]: r for r in cand}
    for j, c in enumerate(pclips):
        r = byname[c]; m = PL["clip_idx"] == j; gm, gf = labels(r)
        n_fr += int(m.sum()); assert m.sum() == r["n_frames"] and (PL["t"][m] == np.arange(r["n_frames"])).all()
        n_eq += int(eq_nan(yg[m], gm))
        fin = np.isfinite(gm); far_le60_eq += int(((gf[fin] == gm[fin]).all()) and not (np.isfinite(gf) & (gf <= 60.0) & ~fin).any())
    info["kL2"] = {"clips": len(pclips), "frames": n_fr, "clips_exactly_equal": n_eq, "PASS": bool(n_eq == len(pclips) and k_o["pool400_clips_equal_first400_by_sha"]), **k_o,
                   "far_copy_equals_capped_rule_at_or_below_60m_clips": far_le60_eq}

    # ---- selection
    sel = {"MID": [], "FAR": []}; nm = nf = 0; order_pos = {"MID": [], "FAR": []}
    for pos, r in enumerate(cand):
        if nm >= N_MID and nf >= N_FAR:
            break
        gm, gf = labels(r); t = np.arange(len(gm))
        if nm < N_MID:
            ix = np.where((t >= H_EGO) & np.isfinite(gm) & (gm >= 30.0) & (gm < 60.0))[0]
            if len(ix):
                sel["MID"].append((r["clip"], cap_rows(ix), gm, len(ix))); order_pos["MID"].append(pos); nm += 1
        if nf < N_FAR:
            ix = np.where((t >= H_EGO) & np.isfinite(gf) & (gf >= 60.0))[0]
            if len(ix):
                sel["FAR"].append((r["clip"], cap_rows(ix), gf, len(ix))); order_pos["FAR"].append(pos); nf += 1
    info["scanned_to_position"] = pos + 1
    out = {}
    for arm in ("MID", "FAR"):
        S = sel[arm]
        out[f"{arm}_clips"] = np.array([s[0] for s in S]); out[f"{arm}_clip_idx"] = np.concatenate([np.full(len(s[1]), j, np.int32) for j, s in enumerate(S)])
        out[f"{arm}_t"] = np.concatenate([s[1] for s in S]).astype(np.int16); out[f"{arm}_gap"] = np.concatenate([s[2][s[1]] for s in S])
        info[arm] = {"n_clips": len(S), "n_rows": int(len(out[f"{arm}_t"])), "n_rows_uncapped": int(sum(s[3] for s in S)), "clips_capped": int(sum(s[3] > CAP for s in S)),
                     "positions_first_last": [order_pos[arm][0], order_pos[arm][-1]],
                     "gap_min_max": [float(out[f"{arm}_gap"].min()), float(out[f"{arm}_gap"].max())],
                     "clips_sha256": hashlib.sha256("\n".join(s[0] for s in S).encode()).hexdigest()}
    # ---- kO2: ADD171's 146 clips are the first 146 MID clips, and their uncapped eligible rows are ADD171's 4,179 rows
    R170 = np.load(f"{WK}/add170/ROWS_POOL.npz", allow_pickle=True)
    c170 = [str(R170["clips"][i]) for i in np.unique(R170["clip_idx"][R170["rows"]])]
    n171 = {}
    for i in R170["rows"]:
        n171.setdefault(str(R170["clips"][R170["clip_idx"][i]]), set()).add(int(R170["t"][i]))
    first146 = [s[0] for s in sel["MID"][:146]]
    rows_eq = all(set(int(x) for x in np.where((np.arange(len(g)) >= H_EGO) & np.isfinite(g) & (g >= 30.0) & (g < 60.0))[0]) == n171[c]
                  for c, _, g, _ in sel["MID"][:146])
    info["kO2"] = {"add171_clips": len(c170), "first146_mid_equal_add171_clips": bool(set(first146) == set(c170)), "uncapped_rows_equal_add171_rows": bool(rows_eq),
                   "add171_rows": int(sum(len(v) for v in n171.values())), "uncapped_first146": int(sum(s[3] for s in sel["MID"][:146]))}
    info["kO2"]["PASS"] = bool(info["kO2"]["first146_mid_equal_add171_clips"] and rows_eq)
    # ---- kF: the cap-lifted rule on lead_eval139 reproduces eval-141's lead_gap at >= 60 m where both exist
    E = np.load(f"{WK}/labels/WUA_LABELS.npz", allow_pickle=True); en = [str(n) for n in E["names"]]; eg = E["Y"][:, en.index("lead_gap")]
    em = {json.loads(l)["clip"]: json.loads(l) for l in open(EVAL_MAN)}
    ze = np.load(f"{TW}/lead_eval139.npz", allow_pickle=True); Re = rows_of(ze)
    d, n_ev60, n_mine_only, n_eval_only, ncl = [], 0, 0, 0, 0
    for j, c in enumerate(E["clips"]):
        s12 = em[str(c)]["sha12"]
        if s12 not in Re:
            continue
        ncl += 1; m = E["clip_idx"] == j; t = E["t"][m].astype(int); T = int(em[str(c)]["n_frames"]); ix = Re[s12]
        _, gf, _ = far_lbl(ze["k"][ix], ze["has"][ix], ze["lead"][ix], ze["gap"][ix], T)
        a, b = eg[m], gf[t]
        n_ev60 += int((np.isfinite(a) & (a >= 60.0)).sum())
        both = np.isfinite(a) & np.isfinite(b) & ((a >= 60.0) | (b >= 60.0))
        d += list(np.abs(a[both] - b[both]))
        n_eval_only += int((np.isfinite(a) & (a >= 60.0) & ~np.isfinite(b)).sum()); n_mine_only += int((np.isfinite(b) & (b >= 60.0) & ~np.isfinite(a)).sum())
    info["kF"] = {"eval_clips_with_lead_rows": ncl, "n_both_at_or_above_60m": len(d), "max_abs_diff_m": float(max(d)) if d else None, "n_eval_label_ge60": n_ev60,
                  "n_eval_ge60_but_rule_nan": n_eval_only, "n_rule_ge60_but_eval_nan": n_mine_only, "PASS": bool(d and max(d) <= 1e-6)}
    info["far_rule_source_sha256"] = hashlib.sha256(far_src.encode()).hexdigest(); info["leadspeed_sha256"] = sha(LS.__file__)
    info["lead_train_sha256"] = sha(f"{TW}/lead_train4572.npz"); info["manifest_sha256"] = sha(f"{TW}/manifest.jsonl"); info["tool_sha256"] = sha(os.path.abspath(__file__))
    np.savez(f"{OUT}/S2_SEL.npz", **out)
    info["S2_SEL_sha256"] = sha(f"{OUT}/S2_SEL.npz")
    json.dump(info, open(f"{OUT}/S2_SEL.json", "w"), indent=1); print(json.dumps(info, indent=1))
    return 0 if (info["kL2"]["PASS"] and info["kO2"]["PASS"] and info["kF"]["PASS"]) else 3


if __name__ == "__main__":
    sys.exit(main())
