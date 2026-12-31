#!/usr/bin/env python3
"""merge_seams.py -- merge per-chunk dev-box seam npz into ONE seam in the merged fan's (sorted-token) order; verify by re-read.
  merge_seams.py --chunks-dir C:/Users/Admin/l7ns2_work/fans/sample_chunks --fan C:/.../fans/sample/fan_R8_LEGAL.npz --out .../seam_R8_LEGAL.npz [--suffix ""|_s1]
Seam keys (inspected): token, fingerprint, source, poses(n,8,3), knots(n,8,2), sampling(2), arm. Per-row arrays are concatenated then reordered to the fan's token order."""
import argparse, glob, json, os, sys
import numpy as np
ROW = ("token", "fingerprint", "source", "poses", "knots")
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks-dir", default="C:/Users/Admin/l7ns2_work/fans/sample_chunks")
    ap.add_argument("--fan", default="C:/Users/Admin/l7ns2_work/fans/sample/fan_R8_LEGAL.npz")
    ap.add_argument("--suffix", default="", help="'' for s0, '_s1' for s1 file names")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fs = sorted(glob.glob(f"{a.chunks_dir}/c*/seam_R8_LEGAL{a.suffix}.npz"))
    if not fs: print("ZZREFUSE_no_chunk_seams " + a.chunks_dir); return 9
    if not os.path.exists(a.fan): print("ZZREFUSE_missing_fan " + a.fan); return 9
    zs = [np.load(f, allow_pickle=False) for f in fs]
    for f, z in zip(fs, zs):
        miss = [k for k in ROW + ("sampling", "arm") if k not in z.files]
        if miss: print(f"ZZREFUSE_missing_keys {f} {miss}"); return 10
    if len({str(z["arm"]) for z in zs}) != 1 or len({tuple(z["sampling"]) for z in zs}) != 1:
        print("ZZREFUSE_chunks_disagree_arm_or_sampling"); return 11
    cat = {k: np.concatenate([z[k] for z in zs]) for k in ROW}
    toks = [str(t) for t in cat["token"]]
    if len(set(toks)) != len(toks): print("ZZREFUSE_duplicate_tokens"); return 12
    fan_toks = [str(t) for t in np.load(a.fan)["token"]]
    if set(fan_toks) != set(toks):
        print(f"ZZREFUSE_token_set_differs seam={len(toks)} fan={len(fan_toks)} only_seam={len(set(toks)-set(fan_toks))} only_fan={len(set(fan_toks)-set(toks))}"); return 13
    pos = {t: i for i, t in enumerate(toks)}
    order = np.asarray([pos[t] for t in fan_toks])
    out = {k: cat[k][order] for k in ROW}
    out["sampling"], out["arm"] = zs[0]["sampling"], zs[0]["arm"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **out)
    z2 = np.load(a.out, allow_pickle=False)
    ok = all(np.array_equal(z2[k], out[k]) and z2[k].dtype == out[k].dtype for k in out)
    ok = ok and [str(t) for t in z2["token"]] == fan_toks
    # per-token check against the chunk source rows
    ck = {str(t): (z["poses"][i], z["knots"][i]) for z in zs for i, t in enumerate(z["token"])}
    ok = ok and all(np.array_equal(z2["poses"][i], ck[t][0]) and np.array_equal(z2["knots"][i], ck[t][1]) for i, t in enumerate(fan_toks))
    print(("ZZMERGE_SEAM_OK " if ok else "ZZMERGE_SEAM_MISMATCH ") + json.dumps({"out": a.out, "n": len(fan_toks), "chunks": len(fs), "arm": str(out["arm"])}))
    return 0 if ok else 14
if __name__ == "__main__": sys.exit(main())
