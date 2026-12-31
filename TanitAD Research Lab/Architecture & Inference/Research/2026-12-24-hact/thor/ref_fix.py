"""ref_fix.py find|apply PART_FOLDER : NAVSIM's reference driver now and then drives another distance when its records are built in one long run (18 of 9,390 scenes of part 0, all in 3 recordings); built again in a small run it drives what the pack holds.
find : the scenes whose reference distance is not the pack's -> fix/ref.json, fix/pack.npz, fix/plans_0.npz (refuses above 1 % of the scenes)
apply: takes the scores from the small run for exactly these scenes, if every reference distance is now the pack's and nothing but the progress score moved; what was replaced stays in fix/was.npz. A second call changes nothing."""
import glob, json, os, sys
import numpy as np
m, G = sys.argv[1], sys.argv[2].rstrip("/") + "/"; X = G + "fix/"; COLS = ("terms", "t_fail", "ddc", "prog", "ref")
P = np.load(G + "pack.npz"); tk, lg, n = P["token"].astype(str), P["log"].astype(str), len(P["token"])
def scores(d, k):
    q = [np.load(f) for f in sorted(glob.glob(d + "/part_*[0-9].npz"))]; r = np.concatenate([z["row"] for z in q]); assert np.array_equal(np.sort(r), np.arange(k)), (d, len(r), k); o = np.argsort(r); return {c: np.concatenate([z[c] for z in q])[o] for c in COLS}
A = scores(G + "s", n); b = np.where(~(np.abs(A["ref"] - P["ref"]) < 1e-3))[0]
if m == "find":
    if len(b) > 0.01 * n: raise SystemExit(f"ZZREFUSE_ref: {len(b)} of {n} scenes, more than 1 %")
    if len(b):
        os.makedirs(X, exist_ok=True); cut = lambda z: {k: (z[k][b] if z[k].ndim and len(z[k]) == n else z[k]) for k in z.files}
        np.savez(X + "pack.npz", **cut(P)); np.savez(X + "plans_0.npz", **cut(np.load(G + "plans_0.npz"))); json.dump({"status": "FIXED", "tokens": tk[b].tolist(), "count": len(b), "token_log": dict(zip(tk[b].tolist(), lg[b].tolist()))}, open(X + "ref.json", "w"))
    print("ZZREF_FOUND", len(b))
else:
    if not len(b): print("ZZREF_NOTHING"); raise SystemExit(0)
    Q = np.load(X + "pack.npz"); assert np.array_equal(Q["token"].astype(str), tk[b]), "other scenes"
    B = scores(X + "s", len(b)); off = np.abs(B["ref"] - P["ref"][b])
    if not off.max() < 1e-3: raise SystemExit(f"ZZREFUSE_ref: {int((off >= 1e-3).sum())} scenes still differ, up to {off.max():.2f} m: {tk[b][off >= 1e-3].tolist()[:20]}")
    same = {c: bool(np.array_equal(A[c][b], B[c])) for c in ("t_fail", "ddc", "prog")}; same["terms but progress"] = bool(np.array_equal(A["terms"][b][..., :4], B["terms"][..., :4]))
    if not all(same.values()): raise SystemExit(f"ZZREFUSE_ref: more than the progress score moved: {same}")
    np.savez(X + "was.npz", token=tk[b], **{c: A[c][b] for c in COLS}); at = {int(i): j for j, i in enumerate(b)}
    for f in sorted(glob.glob(G + "s/part_*[0-9].npz")):
        z = {k: v.copy() for k, v in np.load(f).items()}; hit = [(p, at[int(i)]) for p, i in enumerate(z["row"]) if int(i) in at]
        if hit:
            for c in COLS:
                for p, j in hit: z[c][p] = B[c][j]
            np.savez(f + ".fix.npz", **z); os.replace(f + ".fix.npz", f)
    d = np.abs(A["terms"][b][..., 4] - B["terms"][..., 4]); print(f"ZZREF_FIXED {len(b)} scenes in {len(set(lg[b]))} recordings; reference off by up to {np.abs(A['ref'][b] - P['ref'][b]).max():.2f} m, progress score by up to {d.max():.3f}, mean {d.mean():.3f}; all else equal: {same}")
