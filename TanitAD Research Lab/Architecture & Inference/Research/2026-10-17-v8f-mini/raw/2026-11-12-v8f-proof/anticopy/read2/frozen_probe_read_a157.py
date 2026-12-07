"""frozen_probe_read_a157.py -- card ADD157 section 3, the item read "beside" (decides nothing):
the FROZEN training probe's own reading on eval-141, per arm.

For each ADD157 arm (pseudo seeds 9019..9028, extractions of the frozen reader wua_extract.py):
  * A4-frozen: the same L2 k=5 longitudinal counterfactual rows the A4 read uses (lonp|2|5, lonm|2|5),
    read with g(z) = w . z + b of PROBE_RH_s<b>.pt (the probe the term trained against; NEG arm: its
    own negated probe is NOT used here -- every arm is read with the base's POSITIVE probe, so all
    arms sit on one scale), slope = sum(meas) / sum(expected) with expected = -2.0 * h^2 / 2 as in
    wua_imag.py, clip-cluster bootstrap with wua_a1.boot_w.
  * R2 of the frozen probe on the arm's own encoded L2 states of eval-141 (lead_gap labels, 0..60 m).
CPU only, reads files, writes one JSON + one MD. No pinned file is edited.
"""
import json, os, sys, hashlib
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
import wua_a1 as A1  # noqa: E402

RUNS = ["C0R0_s0", "C1R1_s0", "C1R0_s0", "C0R1_s0", "C0R0_s1", "C1R1_s1", "C1R0_s1", "C0R1_s1", "C0R0b_s0", "NEG_s0"]
SEED = {r: 9019 + i for i, r in enumerate(RUNS)}
RD = "C:/Users/Admin/v8proof_reads_a157"
PROBE = "F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s{b}.pt"
PROBE_SHA = {0: "22defd35f030222b4fc52237ade36cda5d87ac3e70828f6633e81a239cedbfab",
             1: "8e24cf55a775aaec4f8b11d9b1c47822f4a29a8128fe8f7c0470eb1815ee53cf"}
STRIDE_L2 = 2
DT = 0.2


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    Lb = np.load(A1.LAB)
    names = list(Lb["names"]); Y = Lb["Y"]
    out = {"card": "ADD157", "item": "section 3: frozen probe's own eval-141 reading (beside, decides nothing)",
           "tier": "T0", "labels": A1.LAB, "arms": {}}
    for r in RUNS:
        b = int(r[-1])
        pp = PROBE.format(b=b)
        assert sha(pp) == PROBE_SHA[b], pp
        P = torch.load(pp, weights_only=False)
        w = P["w"].double().numpy(); b0 = float(P["b"])
        s = SEED[r]
        E = np.load(f"{RD}/anticopy/A157_{r}/ext/WUA_RH_s{s}.npz")
        assert (E["clip_idx"] == Lb["clip_idx"]).all() and (E["t"] == Lb["t"]).all()
        ci_all, t_all = E["clip_idx"], E["t"].astype(int)
        nc = len(E["clips"])
        key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(ci_all, t_all))}
        L2 = E["L2"].astype(np.float64)
        g = L2 @ w + b0
        y = Y[:, names.index("lead_gap")]
        ok = np.isfinite(y) & (y >= 0) & (y <= 60) & np.isfinite(g)
        r2 = float(1 - ((y[ok] - g[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum())
        rk = list(E["roll_keys"]); R = E["roll"].astype(np.float64)
        ac, at = E["anc_clip"].astype(int), E["anc_t"].astype(int)
        i0 = np.array([key[(c, t)] for c, t in zip(ac, at)])
        h = 5 * STRIDE_L2 * DT
        Zp, Zm = R[rk.index("lonp|2|5")], R[rk.index("lonm|2|5")]
        y0 = y[i0]
        okk = np.isfinite(Zp).all(1) & np.isfinite(Zm).all(1) & np.isfinite(y0)
        meas = (Zp[okk] @ w) - (Zm[okk] @ w)
        exp_ = np.full(okk.sum(), -(2.0) * h ** 2 / 2)
        cc = ac[okk]
        sm = np.bincount(cc, weights=meas, minlength=nc); se = np.bincount(cc, weights=exp_, minlength=nc)
        W = A1.boot_w(nc)
        sl = (W @ sm) / (W @ se)
        out["arms"][r] = {"seed": s, "probe_sha256": PROBE_SHA[b], "frozen_probe_R2_eval141_states": r2, "n_frames_R2": int(ok.sum()),
                          "A4frozen_L2k5_slope": float(sm.sum() / se.sum()),
                          "ci": [float(np.nanpercentile(sl, 2.5)), float(np.nanpercentile(sl, 97.5))],
                          "n": int(okk.sum()), "n_clips": int(len(np.unique(cc)))}
        print(r, json.dumps(out["arms"][r]))
    a = out["arms"]
    out["beside_differences_s0"] = {
        "C1R1-C0R1": a["C1R1_s0"]["A4frozen_L2k5_slope"] - a["C0R1_s0"]["A4frozen_L2k5_slope"],
        "C1R0-C0R0": a["C1R0_s0"]["A4frozen_L2k5_slope"] - a["C0R0_s0"]["A4frozen_L2k5_slope"],
        "NEG-C0R1": a["NEG_s0"]["A4frozen_L2k5_slope"] - a["C0R1_s0"]["A4frozen_L2k5_slope"],
        "floor_abs_C0R0b-C0R0": abs(a["C0R0b_s0"]["A4frozen_L2k5_slope"] - a["C0R0_s0"]["A4frozen_L2k5_slope"])}
    out["script_sha256"] = sha(os.path.abspath(__file__))
    with open(f"{RD}/FROZEN_PROBE_READ_A157.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    with open(f"{RD}/FROZEN_PROBE_READ_A157.md", "w", encoding="utf-8") as f:
        f.write("# ADD157 frozen probe's own eval-141 reading (card section 3, beside, decides nothing; T0)\n\n")
        f.write("| arm | A4-frozen L2 k5 slope | 95% CI (clip bootstrap) | probe R2 on arm's eval states |\n|---|---|---|---|\n")
        for r in RUNS:
            x = a[r]
            f.write(f"| {r} | {x['A4frozen_L2k5_slope']:+.3f} | [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}] | {x['frozen_probe_R2_eval141_states']:.3f} |\n")
        f.write("\nDifferences at RH_s0: " + json.dumps({k: round(v, 4) for k, v in out["beside_differences_s0"].items()}) + "\n")
    print("WROTE", f"{RD}/FROZEN_PROBE_READ_A157.json")


if __name__ == "__main__":
    main()
