"""rebuild164.py -- card ADD167: re-create ADD164's per-arm binned label files, whose working copies under C:/Users/Admin/wua_work/add164
were deleted after banking (only their sha256 records were banked). It applies ADD164's bins.py rule, unedited in substance, to the
unchanged source label files (their sha256 is checked against the banked src_sha256 first), and writes the npz with the zip entry time
set to each candidate second around ADD164's bins step (2026-11-30T00:15:05Z), keeping the first candidate whose sha256 equals the banked
sha256. np.savez stamps the write time into each zip entry, so this is the only way the bytes can match.
  python -I rebuild164.py  -> C:/Users/Admin/wua_work/add167/labels164/<ARM>/WUA_LABELS.npz (+ REBUILD164.json)
Exit 0 only if every arm reproduces its banked sha256 bit-for-bit.
"""
import hashlib, io, json, os, sys, time, zipfile
sys.dont_write_bytecode = True
import numpy as np

W = "C:/Users/Admin/wua_work"
B164 = "F:/TanitAD-scratch/v8proof/wua/add164/results"
OUT = f"{W}/add167/labels164"
CORP = {"pool400": f"{W}/pool400/labels/WUA_LABELS.npz", "eval141": f"{W}/labels/WUA_LABELS.npz"}
BINS = {"NEAR": (0.0, 30.0), "MID": (30.0, 60.0), "FAR": (60.0, np.inf)}
ARMS = {"POOL-NEAR": ("pool400", "NEAR"), "POOL-MID": ("pool400", "MID"), "EVAL-NEAR": ("eval141", "NEAR"), "EVAL-MID": ("eval141", "MID"), "EVAL-FAR": ("eval141", "FAR")}
T0 = 1764461105            # 2026-11-30T00:15:05Z, ADD164's bins step (run_add164.out)


def shab(b):
    return hashlib.sha256(b).hexdigest()


def npz_bytes(arrs, epoch):
    real = time.time
    time.time = lambda: float(epoch)     # zipfile stamps time.localtime(time.time()) into each entry
    try:
        buf = io.BytesIO()
        np.savez(buf, **arrs)
    finally:
        time.time = real
    return buf.getvalue()


def main():
    rep = {}
    ok = True
    for arm, (c, b) in ARMS.items():
        want = json.load(open(f"{B164}/{arm}/labels/WUA_LABELS.npz.json"))
        src = CORP[c]
        sb = open(src, "rb").read()
        r = {"src": src, "src_sha256_equal": shab(sb) == want["src_sha256"]}
        L = np.load(src, allow_pickle=True)
        arrs = {k: L[k] for k in L.files}
        names = [str(n) for n in arrs["names"]]; ig = names.index("lead_gap")
        Y = arrs["Y"].copy(); g = arrs["Y"][:, ig]
        lo, hi = BINS[b]
        inb = np.isfinite(g) & (g >= lo) & (g < hi)
        Y[np.isfinite(g) & ~inb, ig] = np.nan
        arrs["Y"] = Y
        hit = None
        for dt in range(-20, 41):
            bb = npz_bytes(arrs, T0 + dt)
            if shab(bb) == want["sha256"]:
                hit = (dt, bb); break
        r["n_bin_frames"] = int(inb.sum()); r["n_bin_frames_banked"] = want["kN1"]["n_bin_frames"]
        if hit is None:
            r["sha256_equal"] = False
            ok = False
        else:
            p = f"{OUT}/{arm}/WUA_LABELS.npz"
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(hit[1])
            r.update({"sha256_equal": True, "sha256": want["sha256"], "zip_time_offset_s": hit[0], "path": p})
        ok &= r["src_sha256_equal"] and r["n_bin_frames"] == r["n_bin_frames_banked"]
        rep[arm] = r
        print(arm, json.dumps(r))
    rep["PASS"] = bool(ok)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(f"{OUT}/REBUILD164.json", "w"), indent=1)
    print("PASS", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
