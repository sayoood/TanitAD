#!/usr/bin/env python3
"""perclip_a188.py (ADD188) -- per-anchor out-of-fold predictions of ONE checkpoint, and the paired clip-cluster bootstrap of bars 1, 2, 3 and 5 of PREREG_V8F_PROOF_ADD188. CPU, T0.

Why: the banked RESULT_IMAG files hold one skill and one interval per arm, never the per-anchor errors, so a PAIRED interval of "arm minus own-seed control" cannot be formed from them. This module recomputes the per-anchor
values from the checkpoint the way next_arms/a188_design/diag188.py does (the arm's own encoded level-2 states, the frozen ridge readers of wua_imag.fold_models with clip folds, imagined level-2 rollouts under the logged actions
and under the acceleration channel moved by +1 / -1 m/s^2) and CHECKS them against the banked A3 skills (speed and lead_gap, L2 k5 and k15) and the A4 L2 k5 slopes of the same checkpoint (tolerance 1e-6).

  compute --label L --ckpt P --out DIR [--banked RESULT_IMAG.json] [--tree STACK_DIR]   -> DIR/PERCLIP_<L>.npz and DIR/PERCLIP_<L>.json (reproduction check)
Library: read_pair(arm, ctl, W) -> paired bootstrap rows; bars(...) -> bars 1, 2, 3 and 5 of the card. Estimator: paired clip-cluster bootstrap over the 141 clips, ONE weight matrix (A1.boot_w(141), B 2,000) for every arm and pair.
Interval = percentiles 2.5 / 97.5. "separated below 0" = the 97.5th percentile is below 0; "lower bound above 0" = the 2.5th percentile is above 0."""
import json, os, sys, time, hashlib
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np

KIT = os.environ.get("A188_KIT", "F:/TanitAD-scratch/v8proof")
CACHE = os.environ.get("A188_EVAL_CACHE", "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval")
TREE = os.environ.get("A188_TREE", KIT + "/rhacc10k/tree/stack")
TOL = 1e-6
K = 15                                                  # imagined level-2 steps (anchors every 2 frames, 0.2 s a frame, so k5 = 2 s and k15 = 6 s)
CELLS = (("speed", 5), ("speed", 15), ("lead_gap", 5), ("lead_gap", 15))
BANKED_A3 = {"speed|k5": "L2|k5|speed", "speed|k15": "L2|k15|speed", "lead_gap|k5": "L2|k5|lead_gap", "lead_gap|k15": "L2|k15|lead_gap"}
BANKED_A4 = {"speed": "L2|k5|lon|speed", "lead_gap": "L2|k5|lon|lead_gap"}
SIX_S, TWO_S = "speed|k15", "speed|k5"


def _wua():
    sys.path.insert(0, KIT + "/wua")
    import wua_a1 as A1, wua_imag as WI
    return A1, WI


def load_model(ckpt, tree=None):
    import torch
    sys.path.insert(0, tree or TREE)
    from tanitad.models import v8f_mini as M
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = M.V8FMiniConfig(**ck["cfg"])
    m = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    m.load_state_dict(ck["model"], strict=True)
    return m.eval(), tuple(int(x) for x in cfg.wm_rollout_k)


def extract(model, cache=CACHE, log=None):
    """encoded level-2 states of every frame and the three imagined level-2 rollouts (logged actions; acceleration +1; acceleration -1) at the anchors t = 10, 12, .. of every eval clip"""
    import torch
    torch.set_num_threads(int(os.environ.get("A188_THREADS", "4")))
    clips = sorted(json.loads(l)["clip"] for l in open(f"{cache}/manifest.jsonl"))
    st = model.wm.stack
    Z, V, CI, TT, AC, AT = [], [], [], [], [], []
    R = {c: [] for c in ("log", "lonp", "lonm")}
    OFF = {"log": 0.0, "lonp": 1.0, "lonm": -1.0}
    t0 = time.time()
    with torch.no_grad():
        for j, c in enumerate(clips):
            d = torch.load(f"{cache}/clips/{c}.pt", map_location="cpu", weights_only=False, mmap=True)
            x = d["pool4x10"].float()[None]
            T = x.shape[1]
            acc, yr = d["a"].float().clone(), d["yaw_rate"].float().clone()
            V.append(d["v"].float().numpy().copy()); CI.append(np.full(T, j)); TT.append(np.arange(T))
            an = np.arange(10, T - 5, 2); an = an[an + 10 <= T - 1]
            pa = torch.cat([torch.stack([acc, yr], -1), torch.zeros(2 * K, 2)])
            win = torch.stack([pa[t:t + 2 * K] for t in an])
            AC.append(np.full(len(an), j)); AT.append(an)
            z2 = st.encoders[0](model.wm.z1(model._encode({"feats": x})[0][None])[0])
            Z.append(z2.float().numpy())
            for cn, off in OFF.items():
                w = win.clone(); w[:, :, 0] += off
                e = st.act_embed(model.wm.scale_actions(w)); mac = st.macro_encoders[0](e.reshape(len(an), K, 2, -1))
                R[cn].append(st.rollout(2, z2[torch.as_tensor(an)], mac, context=1)[:, [4, 14]].float().numpy())
            del d, x
            if log and (j + 1) % 35 == 0:
                log(f"{j + 1} clips {round(time.time() - t0)} s")
    cat = np.concatenate
    return {"clips": clips, "Z": cat(Z).astype(np.float64), "V": cat(V).astype(np.float64), "CI": cat(CI), "TT": cat(TT), "ac": cat(AC), "at": cat(AT), **{f"R_{k}": cat(v).astype(np.float64) for k, v in R.items()}}


def cells_of(E):
    """per-anchor arrays of the A3 cells (speed, lead_gap at k5 / k15) and the A4 L2 k5 responses, from the extraction E. The readers are those of wua_imag (fold_models) on this arm's own states."""
    A1, WI = _wua()
    Lb = np.load(A1.LAB)
    Y = Lb["Y"]; names = list(Lb["names"])
    CI, TT, Z, ac, at = E["CI"], E["TT"], E["Z"], E["ac"], E["at"]
    assert (CI == Lb["clip_idx"]).all() and (TT == Lb["t"]).all(), "frame order differs from the label file"
    clips = E["clips"]; nc = len(clips); fclip = A1.fold_of(clips)
    key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(CI, TT))}
    i0 = np.array([key[(int(c), int(t))] for c, t in zip(ac, at)]); af = fclip[ac]
    lab = {"speed": E["V"], "lead_gap": Y[:, names.index("lead_gap")].astype(np.float64)}
    out = {"n_clips": nc, "n_anchors": int(len(ac)), "anc_clip": ac, "anc_t": at}
    for var in ("speed", "lead_gap"):
        y = lab[var]; ok = np.isfinite(y)
        P = WI.fold_models(Z[ok], y[ok][:, None], CI[ok], fclip[CI[ok]])

        def pred(X, fsel):
            r = np.full(len(X), np.nan)
            for f in range(5):
                m = (fsel == f) & np.isfinite(X).all(1)
                if m.any():
                    r[m] = WI.apply(P, f, X[m])[:, 0]
            return r
        for ki, k in ((0, 5), (1, 15)):
            h = 2 * k
            fut = np.array([key.get((int(c), int(t) + h), -1) for c, t in zip(ac, at)])
            Zr = E["R_log"][:, ki]
            okk = (fut >= 0) & np.isfinite(Zr).all(1)
            yt = np.full(len(ac), np.nan); yt[okk] = y[fut[okk]]
            okk &= np.isfinite(yt)
            sel = np.where(okk)[0]
            pi, pc, po = pred(Zr[sel], af[sel]), pred(Z[i0[sel]], af[sel]), pred(Z[fut[sel]], af[sel])
            gd = np.isfinite(pi) & np.isfinite(pc) & np.isfinite(po)
            sel = sel[gd]
            out[f"{var}|k{k}"] = {"sel": sel, "cc": ac[sel], "yt": yt[sel], "cp": pc[gd], "pi": pi[gd]}
            if k == 5:                                              # A4: the response to +-1 m/s^2 on the acceleration channel at L2 k5 (the same readers)
                Zp, Zm = E["R_lonp"][:, ki], E["R_lonm"][:, ki]
                o4 = np.isfinite(Zp).all(1) & np.isfinite(Zm).all(1) & np.isfinite(y[i0])
                s4 = np.where(o4)[0]
                meas = pred(Zp[s4], af[s4]) - pred(Zm[s4], af[s4])
                g4 = np.isfinite(meas)
                s4 = s4[g4]
                out[f"A4|{var}"] = {"sel": s4, "cc": ac[s4], "resp": meas[g4]}
    return out


# ---------------------------------------------------------------- estimators
def _cs(cc, v, nc):
    return np.bincount(cc, weights=v, minlength=nc)


def skill_point_boot(c, W):
    """skill 1 - sum(err_imag) / sum(err_copy) and its bootstrap values (same W for every arm)"""
    nc = W.shape[1]
    se, sc = _cs(c["cc"], (c["yt"] - c["pi"]) ** 2, nc), _cs(c["cc"], (c["yt"] - c["cp"]) ** 2, nc)
    return float(1 - se.sum() / sc.sum()), 1 - (W @ se) / (W @ sc)


def a3_ci(c, W):
    """the banked interval of A3: percentiles of (W sc - W si) / (W n), copy minus imagined mean squared error"""
    nc = W.shape[1]
    se, sc, n = _cs(c["cc"], (c["yt"] - c["pi"]) ** 2, nc), _cs(c["cc"], (c["yt"] - c["cp"]) ** 2, nc), _cs(c["cc"], np.ones(len(c["cc"])), nc)
    d = (W @ sc - W @ se) / (W @ n)
    return [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]


def a4_slope(c, W, var, h_s=2.0):
    """A4 slope sum(response) / sum(expected) with the expected change of wua_imag (speed 2h, lead_gap -h^2), and its bootstrap values"""
    nc = W.shape[1]
    a = c[f"A4|{var}"]
    e = 2.0 * h_s if var == "speed" else -(2.0) * h_s ** 2 / 2
    sm, se = _cs(a["cc"], a["resp"], nc), _cs(a["cc"], np.full(len(a["cc"]), e), nc)
    return float(sm.sum() / se.sum()), (W @ sm) / (W @ se), [float(np.nanpercentile((W @ sm) / (W @ se), 2.5)), float(np.nanpercentile((W @ sm) / (W @ se), 97.5))]


def pct(b):
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def same_anchors(a, b, cell):
    return bool(np.array_equal(a[cell]["sel"], b[cell]["sel"]) and np.array_equal(a[cell]["yt"], b[cell]["yt"], equal_nan=True) and np.array_equal(a[cell]["cc"], b[cell]["cc"]))


def read_pair(arm, ctl, W):
    """paired differences arm - control on the same anchors and the same resamples: A3 speed skill at 2 s and 6 s (+ lead_gap beside), A4 speed slope at 2 s (+ lead_gap beside). Every row: point, interval, boot array (not kept in the result file)."""
    rows = {}
    for cell in ("speed|k5", "speed|k15", "lead_gap|k5", "lead_gap|k15"):
        if not same_anchors(arm, ctl, cell):
            raise ValueError(f"anchors differ between the arm and the control on {cell}")
        sa, ba = skill_point_boot(arm[cell], W)
        sc, bc = skill_point_boot(ctl[cell], W)
        rows["A3|" + cell] = {"arm": sa, "control": sc, "D": sa - sc, "interval": pct(ba - bc), "boot": ba - bc, "n": int(len(arm[cell]["cc"]))}
    for var in ("speed", "lead_gap"):
        sa, ba, _ = a4_slope(arm, W, var)
        sc, bc, _ = a4_slope(ctl, W, var)
        rows["A4|" + var] = {"arm": sa, "control": sc, "D": sa - sc, "interval": pct(ba - bc), "boot": ba - bc, "n": int(len(arm[f"A4|{var}"]["cc"]))}
    return rows


def sep_below(iv):
    return bool(iv[1] < 0)


def bars(pairs, W=None):
    """pairs: {name: read_pair rows} for exactly the two pairs of the card. Bars 1, 2, 3 of the card (bar 5 is bar5()).
    bar 1: D6 > 0 (point) on BOTH pairs, and the lower bound of the mean of the two pairs (per resample, the same resamples) above 0.
    bar 2: the 2 s skill difference not separated below 0 on either pair.   bar 3: the A4 2 s speed slope difference not separated below 0 on either pair."""
    names = sorted(pairs)
    d6 = {n: pairs[n]["A3|speed|k15"] for n in names}
    mean_b = np.mean([d6[n]["boot"] for n in names], axis=0)
    mean_pt = float(np.mean([d6[n]["D"] for n in names]))
    iv = pct(mean_b)
    b1 = bool(all(d6[n]["D"] > 0 for n in names) and iv[0] > 0)
    b2 = bool(all(not sep_below(pairs[n]["A3|speed|k5"]["interval"]) for n in names))
    b3 = bool(all(not sep_below(pairs[n]["A4|speed"]["interval"]) for n in names))
    return {"bar1": {"pass": b1, "D6": {n: d6[n]["D"] for n in names}, "D6_interval": {n: d6[n]["interval"] for n in names}, "mean_D6": mean_pt, "mean_interval": iv, "rule": "D6 > 0 on both pairs and the 2.5th percentile of the mean of the two pairs above 0"},
            "bar2": {"pass": b2, "D2": {n: pairs[n]["A3|speed|k5"]["D"] for n in names}, "interval": {n: pairs[n]["A3|speed|k5"]["interval"] for n in names}, "separated_below": {n: sep_below(pairs[n]["A3|speed|k5"]["interval"]) for n in names}},
            "bar3": {"pass": b3, "D_slope": {n: pairs[n]["A4|speed"]["D"] for n in names}, "interval": {n: pairs[n]["A4|speed"]["interval"] for n in names}, "separated_below": {n: sep_below(pairs[n]["A4|speed"]["interval"]) for n in names},
                     "arm_control_slopes": {n: [pairs[n]["A4|speed"]["arm"], pairs[n]["A4|speed"]["control"]] for n in names}}}


def bar5(rows):
    """the deliberate regression: V2Eb_s0 - C0R0Bb_s0 on the 6 s cell must read separated below 0 (point value about -0.40)"""
    r = rows["A3|speed|k15"]
    return {"pass": bool(sep_below(r["interval"])), "D": r["D"], "interval": r["interval"], "card_point_value": -0.40}


def strip_boot(rows):
    return {k: {a: b for a, b in v.items() if a != "boot"} for k, v in rows.items()}


# ---------------------------------------------------------------- reproduction of the banked values
def reproduce(c, banked, W):
    """every banked A3 skill (speed, lead_gap; L2 k5, k15), its interval, the A4 L2 k5 slopes and their intervals against the arm's own banked RESULT_IMAG; returns rows and ok (all <= 1e-6)"""
    rows, ok = {}, True
    for k, bk in BANKED_A3.items():
        b = banked["A3"][bk]
        sk, _ = skill_point_boot(c[k], W)
        ci = a3_ci(c[k], W)
        r = {"banked_skill": b["skill"], "skill": sk, "absdiff_skill": abs(sk - b["skill"]), "n": int(len(c[k]["cc"])), "banked_n": b["n"], "absdiff_ci": max(abs(ci[0] - b["ci"][0]), abs(ci[1] - b["ci"][1]))}
        r["absdiff_ci_in_skill_units"] = r["absdiff_ci"] / b["mse_copy"]          # the A3 interval is in squared units of the variable; divide by the copy error to compare on the skill scale
        r["ok"] = bool(r["absdiff_skill"] <= TOL and r["n"] == r["banked_n"] and r["absdiff_ci_in_skill_units"] <= TOL)
        rows["A3|" + k] = r; ok &= r["ok"]
    for var, bk in BANKED_A4.items():
        b = banked["A4"][bk]
        sl, _, ci = a4_slope(c, W, var)
        r = {"banked_slope": b["slope"], "slope": sl, "absdiff_slope": abs(sl - b["slope"]), "n": int(len(c[f"A4|{var}"]["cc"])), "banked_n": b["n"], "absdiff_ci": max(abs(ci[0] - b["ci"][0]), abs(ci[1] - b["ci"][1]))}
        r["ok"] = bool(r["absdiff_slope"] <= TOL and r["n"] == r["banked_n"] and r["absdiff_ci"] <= TOL)
        rows["A4|" + var] = r; ok &= r["ok"]
    return rows, bool(ok)


# ---------------------------------------------------------------- npz io
def save(c, path):
    flat = {}
    for k, v in c.items():
        if isinstance(v, dict):
            for a, b in v.items():
                flat[f"{k}::{a}"] = np.asarray(b)
        else:
            flat[k] = np.asarray(v)
    np.savez_compressed(path, **flat)


def load(path):
    z = np.load(path, allow_pickle=False)
    c = {}
    for k in z.files:
        if "::" in k:
            a, b = k.split("::", 1)
            c.setdefault(a, {})[b] = z[k]
        else:
            c[k] = z[k][()] if z[k].ndim == 0 else z[k]
    return c


def weights(nc=141):
    A1, _ = _wua()
    return A1.boot_w(nc)


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compute"])
    ap.add_argument("--label", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--banked"); ap.add_argument("--tree")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    model, rk = load_model(a.ckpt, a.tree)
    E = extract(model, log=lambda s: print(a.label, s, flush=True))
    c = cells_of(E)
    c["wm_rollout_k_built"] = np.array(rk)
    W = weights(c["n_clips"])
    res = {"label": a.label, "ckpt": a.ckpt, "ckpt_sha256": hashlib.sha256(open(a.ckpt, "rb").read()).hexdigest(), "built_wm_rollout_k": list(rk), "seconds": round(time.time() - t0)}
    if a.banked:
        rows, ok = reproduce(c, json.load(open(a.banked)), W)
        res.update({"banked": a.banked, "reproduction": rows, "reproduces_1e-6": ok})
    save(c, f"{a.out}/PERCLIP_{a.label}.npz")
    json.dump(res, open(f"{a.out}/PERCLIP_{a.label}.json", "w"), indent=1)
    print(a.label, "reproduces" if res.get("reproduces_1e-6") else "NO-REPRO-CHECK-OR-FAIL", res["seconds"], "s")
    return 0 if (not a.banked or res["reproduces_1e-6"]) else 4


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
