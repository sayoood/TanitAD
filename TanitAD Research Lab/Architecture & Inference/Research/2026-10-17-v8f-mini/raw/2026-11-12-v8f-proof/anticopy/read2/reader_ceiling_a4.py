"""reader_ceiling_a4.py -- ADD179 design diagnostic (beside, decides nothing; T0, CPU, zero training).

Instrument calibration of the frozen A4 reader (wua_imag.py, ADD155 section 4). A4 reads the imagined lead-gap
response through out-of-fold ridge probes on eval-141 L2 states (OOF R^2 ~0.25 at RH_s0). A weak linear probe
ATTENUATES every change it reads, so a world model whose imagined state change equals the real encoded change
would read a slope well below 1. This measures that ceiling on REAL data, no imagination involved:
  for every anchor (clip, t) of the extraction with a real future frame at t + h (L2 k5: h = 10 frames = 2.0 s),
  dg_hat = probe(z_L2[t + h]) - probe(z_L2[t])   (the reader's own fold models, exactly as A4 applies them)
  dg     = lead_gap[t + h] - lead_gap[t]          (labels, both ends present, 0..60 m)
  ceiling slope = sum(dg_hat * dg) / sum(dg ** 2)  (through the origin; clip-cluster bootstrap with wua_a1.boot_w)
Same for 'speed' (the A4 lon|speed cell's reader) and for the ADD157 frozen TRAIN probe applied to the same pairs.
If the lead-gap ceiling is far below 0.5, ADD155's KINEMATIC band [0.5, 1.5] is out of reach for a faithful model.
Reads extractions only (C:/Users/Admin/wua_work/ext/WUA_RH_s<b>.npz); writes READER_CEILING_A4.json in --out.
"""
import argparse, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
import wua_a1 as A1  # noqa: E402
import wua_imag as WI  # noqa: E402

PROBE = "F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s{b}.pt"


def slope_boot(num, den, cc, nc, W):
    sn, sd = np.bincount(cc, weights=num, minlength=nc), np.bincount(cc, weights=den, minlength=nc)
    sl = (W @ sn) / (W @ sd)
    return float(sn.sum() / sd.sum()), [float(np.nanpercentile(sl, 2.5)), float(np.nanpercentile(sl, 97.5))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", default="0,1,2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    Lb = np.load(A1.LAB)
    names = list(Lb["names"]); Y = Lb["Y"]
    gap = Y[:, names.index("lead_gap")]
    res = {"item": "A4 reader ceiling on real 2.0 s changes (beside, decides nothing; T0)", "bases": {}}
    for b in [int(x) for x in a.bases.split(",")]:
        E = np.load(f"{A1.EXT}/WUA_RH_s{b}.npz")
        assert (E["clip_idx"] == Lb["clip_idx"]).all() and (E["t"] == Lb["t"]).all()
        ci, t = E["clip_idx"].astype(int), E["t"].astype(int)
        clips = list(E["clips"]); nc = len(clips); fclip = A1.fold_of(clips)
        key = {(int(c), int(tt)): i for i, (c, tt) in enumerate(zip(ci, t))}
        L2 = E["L2"].astype(np.float64); v = E["v"].astype(np.float64)
        W = A1.boot_w(nc)
        h = 5 * WI.STRIDE[2]
        rec = {"h_frames": int(h), "h_s": round(h * WI.DT, 1)}
        for var, y in (("lead_gap", gap), ("speed", v)):
            ok = np.isfinite(y)
            if var == "lead_gap":
                ok &= (y >= 0) & (y <= 60)
            P = WI.fold_models(L2[ok], y[ok][:, None], ci[ok], fclip[ci[ok]])
            ac, at = E["anc_clip"].astype(int), E["anc_t"].astype(int)
            i0 = np.array([key[(c, tt)] for c, tt in zip(ac, at)])
            fut = np.array([key.get((c, tt + h), -1) for c, tt in zip(ac, at)])
            m = (fut >= 0)
            m[m] &= ok[i0[m]] & ok[fut[m]]
            i0m, ifm, cc = i0[m], fut[m], ac[m]
            f = fclip[cc]
            p0, p1 = np.full(len(i0m), np.nan), np.full(len(i0m), np.nan)
            for k in range(5):
                s = f == k
                if s.any():
                    p0[s] = WI.apply(P, k, L2[i0m[s]])[:, 0]
                    p1[s] = WI.apply(P, k, L2[ifm[s]])[:, 0]
            dgh, dg = p1 - p0, y[ifm] - y[i0m]
            g = np.isfinite(dgh) & np.isfinite(dg)
            sl, ci95 = slope_boot(dgh[g] * dg[g], dg[g] ** 2, cc[g], nc, W)
            # OOF R^2 of the reader on these frames (levels), for the attenuation reading
            lv = np.concatenate([p0[g], p1[g]]); yy = np.concatenate([y[i0m][g], y[ifm][g]])
            r2 = float(1 - ((yy - lv) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
            rec[var] = {"reader_ceiling_slope": sl, "ci": ci95, "n_pairs": int(g.sum()), "n_clips": int(len(np.unique(cc[g]))),
                        "reader_oof_r2_on_pair_frames": r2, "sd_real_change": float(dg[g].std())}
            if var == "lead_gap" and b in (0, 1):
                Pf = torch.load(PROBE.format(b=b), weights_only=False)
                wf, bf = Pf["w"].double().numpy(), float(Pf["b"])
                dgf = (L2[ifm] @ wf) - (L2[i0m] @ wf)
                slf, cif = slope_boot(dgf[g] * dg[g], dg[g] ** 2, cc[g], nc, W)
                rec[var]["frozen_train_probe_ceiling_slope"] = slf
                rec[var]["frozen_train_probe_ci"] = cif
        res["bases"][f"RH_s{b}"] = rec
        print(b, json.dumps(rec), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "READER_CEILING_A4.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
