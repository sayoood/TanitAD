"""reader_ceiling_a179.py -- ADD179 reader ceiling c*_X (bar 1 and the section 6 ceiling control; T0, CPU, zero training). New file beside reader_ceiling_a4.py (landed; unedited).
Same computation as reader_ceiling_a4.py (the frozen A4 lead-gap reader's own out-of-fold fold models applied to REAL 2.0 s changes of the L2 states of ONE extraction), with the extraction given as a path:
  python reader_ceiling_a179.py --ext <WUA_RH_s<P>.npz> --label <label> --out <dir>
  for every anchor (clip, t) with a real frame at t + h (L2 k5: h = 10 frames = 2.0 s):  dg_hat = probe(z_L2[t + h]) - probe(z_L2[t]),  dg = lead_gap[t + h] - lead_gap[t] (0..60 m, both ends present)
  c* = sum(dg_hat * dg) / sum(dg ** 2), clip-cluster bootstrap with wua_a1.boot_w.  Also the speed reader (beside).
The fold models are fitted on THIS extraction's own states (the arm's own), as in the diagnostic. Writes <out>/READER_CEILING.json: {label, ext, ext_sha256, lead_gap: {reader_ceiling_slope, ci, n_pairs, n_clips, ...}, speed: {...}}."""
import argparse, hashlib, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
import wua_a1 as A1  # noqa: E402
import wua_imag as WI  # noqa: E402


def slope_boot(num, den, cc, nc, W):
    sn, sd = np.bincount(cc, weights=num, minlength=nc), np.bincount(cc, weights=den, minlength=nc)
    sl = (W @ sn) / (W @ sd)
    return float(sn.sum() / sd.sum()), [float(np.nanpercentile(sl, 2.5)), float(np.nanpercentile(sl, 97.5))]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ceiling(ext_path):
    Lb = np.load(A1.LAB)
    names = list(Lb["names"]); Y = Lb["Y"]
    gap = Y[:, names.index("lead_gap")]
    E = np.load(ext_path)
    assert (E["clip_idx"] == Lb["clip_idx"]).all() and (E["t"] == Lb["t"]).all(), "extraction rows differ from the label rows"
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
        lv = np.concatenate([p0[g], p1[g]]); yy = np.concatenate([y[i0m][g], y[ifm][g]])
        r2 = float(1 - ((yy - lv) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
        rec[var] = {"reader_ceiling_slope": sl, "ci": ci95, "n_pairs": int(g.sum()), "n_clips": int(len(np.unique(cc[g]))), "reader_oof_r2_on_pair_frames": r2, "sd_real_change": float(dg[g].std())}
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rec = ceiling(a.ext)
    res = dict(rec, label=a.label, ext=a.ext, ext_sha256=sha(a.ext), item="A4 reader ceiling c* on real 2.0 s changes of this extraction's own L2 states (ADD179 bar 1 denominator; T0)")
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "READER_CEILING.json"), "w"), indent=1)
    print(a.label, json.dumps({k: res[k] for k in ("lead_gap", "speed")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
