"""make_rc_readout.py -- PREREG_RIDGEHEAD_C (H-ST-RH-3): RC's readout files = RW's readout files with w set to zero (every other key copied exactly), so r(h) = ((h - mu) / sd) . 0 + b = b = c_K.
RW's file sha256 is checked against the prereg's values FIRST; RW's files are only read.  CPU only, no fit.
usage: python -I -X utf8 make_rc_readout.py            -> RC/out/readout_s0.npz, readout_s1.npz, RC/out/readout_make.json"""
import hashlib
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
RW_OUT = NR + "/ridgehead_w/out"
OUT = HERE + "/out"
RW_SHA = {0: "3b4e9fa989e5156d682b8614d4a0b9b05a56849a11c8d7950c06e5e9a3ec3650", 1: "217fc5af9e51313efd464eeb3280c79c974471556c200cfc204eab0a2cc07547"}     # PREREG_RIDGEHEAD_C, Arms


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make(k, rw_out=None, out=None, rw_sha=None):
    """one seed: check RW's file sha256, write RC's file with w = 0.  Refuses to write anywhere but under RC/out (never into ridgehead_w)."""
    rw_out, out, rw_sha = rw_out or RW_OUT, out or OUT, rw_sha or RW_SHA
    src, dst = f"{rw_out}/readout_s{k}.npz", f"{out}/readout_s{k}.npz"
    if os.path.realpath(dst) == os.path.realpath(src) or "ridgehead_w" in os.path.realpath(dst).replace("\\", "/"):
        raise SystemExit(f"REFUSED: the target {dst} is RW's folder")
    got = sha256_file(src)
    if got != rw_sha[k]:
        raise SystemExit(f"REFUSED: RW's readout_s{k}.npz sha256 {got} != the prereg's {rw_sha[k]}")
    z = np.load(src, allow_pickle=False)
    d = {n: np.array(z[n]) for n in z.files}
    d["w"] = np.zeros_like(d["w"])
    os.makedirs(out, exist_ok=True)
    np.savez(dst + ".tmp.npz", **d)
    os.replace(dst + ".tmp.npz", dst)
    return {"seed": k, "rw_file": src, "rw_sha256": got, "rc_file": dst, "rc_sha256": sha256_file(dst), "c_K_m_per_s": float(d["b"]), "n_w": int(d["w"].size), "max_abs_w": float(np.abs(d["w"]).max()), "keys": sorted(d)}


def main():
    res = [make(k) for k in (0, 1)]
    json.dump({"note": "RC readout = RW readout with w = 0; mu, sd, b and every other key copied exactly", "seeds": res}, open(OUT + "/readout_make.json", "w", encoding="utf-8"), indent=1)
    for r in res:
        print("RC readout s%d c_K %.6f sha %s" % (r["seed"], r["c_K_m_per_s"], r["rc_sha256"][:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
