"""calib179.py -- card ADD179 section 3: the CALIBRATED training probes (CPU, zero training of the model).

For base b the ADD157-rule frozen probe g_b (fit_probe.py, 226 train clips; s0 / s1 = ADD157's files, s2 fitted with the
same tool and rule) is applied to REAL 2.0 s changes of train-split L2 states:
  states  = probe_design_diag.py's cache states_s<b>_every4.npz (every 4th train clip in sha12 order after the 540:600
            holdout; L2 = encoders[0](wm.z1(adapter tokens)) of each frame alone, base checkpoint, no training);
  clips   = those with j % 5 != 0 (j = position in the every-4th list): the probe's own 226 fit clips (j % 5 == 0) are OUT;
  pairs   = frames (f, f + 10) of one clip (5 Hz: 2.0 s), lead labels at raw frames 2f and 2f + 20 (lead == 1, 0..60 m);
  c_b     = sum(dg_hat * dg) / sum(dg ** 2), dg_hat = g_b(z[f + 10]) - g_b(z[f]), dg = gap[2f + 20] - gap[2f];
            clip-cluster bootstrap B 2,000 (seed 179) for the interval, reported.
c_b is rounded to 3 significant figures (c_r). Written (act_cons_rh.save_probe, meta.base_sha256 kept):
  PROBE179_RH_s<b>.pt   = g_b / c_r   (w / c_r, b / c_r): the term's zero is probe slope c_r, the faithful target;
                          the arm's weight W = 0.0001 * c_r keeps ADD157's coefficient 0.0001 on |dg + c_r * 0.5 d T^2|;
  PROBE179_RH_s0_N3.pt  = g_0 * (-1/3): the term's zero is probe slope -3 (below RH's own -0.8 to -1.0); W = 0.0003
                          keeps the coefficient 0.0001.
Writes CALIB179.json and PROBES.sha256 in --out. Refuses if c_b <= 0 or its interval includes 0 (a probe that cannot see
a real gap change cannot define a target).
"""
import argparse, hashlib, json, math, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_probe as FP  # noqa: E402

DIAG = "F:/TanitAD-scratch/v8proof/actcons179/diag"
BASE_PROBE = {0: "F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s0.pt",
              1: "F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s1.pt",
              2: "F:/TanitAD-scratch/v8proof/actcons179/probe0/PROBE_RH_s2.pt"}
H = 10
B = 2000


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sig3(x):
    return float(f"{x:.3g}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bases", default="0,1,2")
    a = ap.parse_args(argv)
    FP.EVERY = 4
    sub, _, _ = FP.subset()
    z = np.load(FP.LEAD, allow_pickle=True)
    sh, kk, ld, gp = (np.asarray(z["sha12"]).astype(str), np.asarray(z["k"], np.int64),
                      np.asarray(z["lead"], np.int64), np.asarray(z["gap"], np.float64))
    sys.path.insert(0, os.path.join(FP.TREE, "stack"))
    from tanitad.models import act_cons_rh as ACR
    os.makedirs(a.out, exist_ok=True)
    rec = {"card": "ADD179", "tool_sha256": sha(os.path.abspath(__file__)), "h_frames": H, "bootstrap_B": B, "bases": {}, "files": {}}
    rng = np.random.default_rng(179)
    for b in [int(x) for x in a.bases.split(",")]:
        C = np.load(f"{DIAG}/states_s{b}_every4.npz")
        Z, CI, J = C["Z"].astype(np.float64), C["CI"], C["J"]
        P = torch.load(BASE_PROBE[b], weights_only=False)
        w, b0 = P["w"].double().numpy(), float(P["b"])
        assert P["meta"]["base_sha256"] == json.load(open(f"{FP.INPUTS}/INPUTS.json"))[f"inputs/RH_s{b}/ckpt_last.pt"]["sha256"]
        g = Z @ w + b0
        num, den, cl = [], [], []
        for ci in np.unique(CI):
            if int(ci) % 5 == 0:
                continue
            r = sub[int(ci)]
            sel = sh == r["sha12"]
            lab = {int(k): float(x) for k, l, x in zip(kk[sel], ld[sel], gp[sel]) if l == 1 and np.isfinite(x) and FP.GAP_LO <= x <= FP.GAP_HI}
            m = CI == ci
            gj = dict(zip(J[m].astype(int), g[m]))
            for f in gj:
                if f + H in gj and 2 * f in lab and 2 * (f + H) in lab:
                    dg = lab[2 * (f + H)] - lab[2 * f]
                    num.append((gj[f + H] - gj[f]) * dg); den.append(dg * dg); cl.append(int(ci))
        num, den, cl = np.array(num), np.array(den), np.array(cl)
        u, inv = np.unique(cl, return_inverse=True)
        sn, sd = np.bincount(inv, weights=num), np.bincount(inv, weights=den)
        c = float(sn.sum() / sd.sum())
        bs = []
        for _ in range(B):
            k = rng.integers(0, len(u), len(u))
            bs.append(sn[k].sum() / sd[k].sum())
        ci95 = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        if not (c > 0 and ci95[0] > 0):
            raise SystemExit(f"REFUSED: base {b} probe ceiling c = {c} interval {ci95}: the probe cannot define a faithful target")
        cr = sig3(c)
        rec["bases"][f"RH_s{b}"] = {"base_probe": BASE_PROBE[b], "base_probe_sha256": sha(BASE_PROBE[b]), "c": c, "ci": ci95, "c_r": cr,
                                    "w_act_cons": float(f"{0.0001 * cr:.6g}"), "n_pairs": int(len(num)), "n_clips": int(len(u))}
        meta = {**P["meta"], "card": "ADD179", "scaled_from": BASE_PROBE[b], "scale": 1.0 / cr, "target_probe_slope": cr}
        p = os.path.join(a.out, f"PROBE179_RH_s{b}.pt")
        rec["files"][f"s{b}"] = ACR.save_probe(p, torch.as_tensor(w / cr, dtype=torch.float32), b0 / cr, meta)
        if b == 0:
            pn = os.path.join(a.out, "PROBE179_RH_s0_N3.pt")
            metan = {**P["meta"], "card": "ADD179", "scaled_from": BASE_PROBE[0], "scale": -1.0 / 3.0, "target_probe_slope": -3.0, "negated": True}
            rec["files"]["s0_N3"] = ACR.save_probe(pn, torch.as_tensor(-w / 3.0, dtype=torch.float32), -b0 / 3.0, metan)
        print(b, json.dumps(rec["bases"][f"RH_s{b}"]), flush=True)
    json.dump(rec, open(os.path.join(a.out, "CALIB179.json"), "w"), indent=1)
    with open(os.path.join(a.out, "PROBES.sha256"), "w", newline="\n") as fh:
        for k, h in rec["files"].items():
            fh.write(f"{h}  PROBE179_RH_{k}.pt\n")
    print(json.dumps(rec["files"]))


if __name__ == "__main__":
    main()
