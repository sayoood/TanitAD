"""probe_direction_diag_a157.py -- ADD179 design diagnostic (beside, decides nothing; T0, CPU).

Question: why does ADD157's C1 term move its own frozen probe's read by ~+1.7 slope units while the
A4 reader's out-of-fold probe moves only ~+0.4? Two candidate causes:
  (drift)     the representation moved, so the frozen probe stops tracking the gap -> refit-probe lever;
  (direction) the A4-style probe points elsewhere in L2 and the term moved the state only along the
              frozen w -> probe-set lever.
For arms C0R0_s0, C1R0_s0, C1R1_s0, C0R1_s0 (and s1 pairs) it fits A4-style ridge probes on the arm's own
eval-141 L2 states (lead_gap 0..60 m) at each alpha of wua_a1.ALPHAS (in-sample, full data) and reports:
  * cosine(w_frozen, w_alpha) in raw L2 units;
  * the k5 L2 longitudinal counterfactual slope read by each probe (sum meas / sum exp, as wua_imag);
  * the decomposition of the mean rollout difference Zp - Zm into the w_frozen direction and the rest.
Reads files only; writes PROBE_DIRECTION_DIAG_A157.json next to the A157 reads.
"""
import json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch
from sklearn.linear_model import Ridge
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
import wua_a1 as A1  # noqa: E402

RUNS = ["C0R0_s0", "C1R1_s0", "C1R0_s0", "C0R1_s0", "C0R0_s1", "C1R1_s1", "C1R0_s1", "C0R1_s1", "C0R0b_s0", "NEG_s0"]
SEED = {r: 9019 + i for i, r in enumerate(RUNS)}
RD = "C:/Users/Admin/v8proof_reads_a157"
PROBE = "F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s{b}.pt"
H = 5 * 2 * 0.2


def main():
    Lb = np.load(A1.LAB)
    names = list(Lb["names"]); Y = Lb["Y"]
    y_all = Y[:, names.index("lead_gap")]
    out = {"item": "ADD179 design diagnostic: probe direction vs drift (beside, T0)", "arms": {}}
    for r in ["C0R0_s0", "C1R0_s0", "C1R1_s0", "C0R1_s0", "C0R0_s1", "C1R0_s1", "C1R1_s1", "C0R1_s1"]:
        b = int(r[-1])
        P = torch.load(PROBE.format(b=b), weights_only=False)
        wf = P["w"].double().numpy()
        E = np.load(f"{RD}/anticopy/A157_{r}/ext/WUA_RH_s{SEED[r]}.npz")
        L2 = E["L2"].astype(np.float64)
        ok = np.isfinite(y_all) & (y_all >= 0) & (y_all <= 60)
        X, y = L2[ok], y_all[ok]
        m, s = X.mean(0), X.std(0) + 1e-8
        rk = list(E["roll_keys"]); R = E["roll"].astype(np.float64)
        Zp, Zm = R[rk.index("lonp|2|5")], R[rk.index("lonm|2|5")]
        key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(E["clip_idx"], E["t"].astype(int)))}
        i0 = np.array([key[(int(c), int(t))] for c, t in zip(E["anc_clip"], E["anc_t"])])
        okk = np.isfinite(Zp).all(1) & np.isfinite(Zm).all(1) & np.isfinite(y_all[i0])
        D = (Zp - Zm)[okk]
        exp_sum = -2.0 * H ** 2 / 2 * okk.sum()
        rec = {"n_frames": int(ok.sum()), "n_anchors": int(okk.sum()),
               "frozen": {"slope": float((D @ wf).sum() / exp_sum),
                          "R2": float(1 - ((y - (X @ wf + float(P["b"]))) ** 2).sum() / ((y - y.mean()) ** 2).sum())},
               "alphas": {}}
        uf = wf / np.linalg.norm(wf)
        Dm = D.mean(0)
        rec["mean_delta_norm"] = float(np.linalg.norm(Dm))
        rec["mean_delta_share_along_wfrozen"] = float((Dm @ uf) ** 2 / (Dm @ Dm))
        for al in A1.ALPHAS:
            rg = Ridge(alpha=al).fit((X - m) / s, y)
            w = rg.coef_ / s
            pred = (X - m) / s @ rg.coef_ + rg.intercept_
            r2 = float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
            rec["alphas"][str(al)] = {"cos_wfrozen": float(w @ wf / np.linalg.norm(w) / np.linalg.norm(wf)),
                                     "slope": float((D @ w).sum() / exp_sum), "R2_insample": r2}
        out["arms"][r] = rec
        print(r, json.dumps({"frozen": rec["frozen"], "share": rec["mean_delta_share_along_wfrozen"],
                             "alphas": {k: (round(v["cos_wfrozen"], 3), round(v["slope"], 3), round(v["R2_insample"], 3)) for k, v in rec["alphas"].items()}}))
    with open(f"{RD}/PROBE_DIRECTION_DIAG_A157.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
