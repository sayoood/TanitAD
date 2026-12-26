#!/usr/bin/env python3
"""HC40 (PREREG_VDAC_TRK section 5): the margin-calibration set.  The FIRST 40 logs, by ascending (sha256(log name utf-8) hex, name), of the label store's navtrain logs
that are absent from navtest (the navtest store's logs AND, as a second source, the 136 per-log files of the navtest dump).  Same hash convention as vdac_build_h48.py.
Writes HC40.txt (one log per line, sorted by name, LF) and HC40.sha256 (sha256 of the list file's bytes).   CPU only, reads two manifests.
  vdt_hc40.py --store <label_store> --navtest-store <label_store_navtest> [--navtest-dump <dir of <log>.npz>] --out <dir>
"""
import argparse, hashlib, json, os, sys

PINNED_STORE_SHA256 = "4a17db673b1548ba35724ab848a7dc551e4b0bc1e49c57ae93e6357454bf287a"
N = 40


def log_key(name):
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def store_logs(store, pinned=None):
    man = json.load(open(os.path.join(store, "manifest.json"), encoding="utf-8"))
    if pinned and man.get("store_sha256") != pinned:
        raise SystemExit(f"REFUSED: store_sha256 {man.get('store_sha256')} is not the pinned {pinned}")
    out = {}
    for rel, ent in man["files"].items():
        if not (rel.startswith("shards/") and rel.endswith(".aux1")):
            raise SystemExit(f"REFUSED: unexpected manifest entry {rel}")
        out[rel[len("shards/"):-len(".aux1")]] = int(ent["n"])
    return out


def build(store, navtest_store, navtest_dump=None):
    tr = store_logs(store, PINNED_STORE_SHA256)
    nt = set(store_logs(navtest_store))
    if navtest_dump:
        nt2 = {f[:-4] for f in os.listdir(navtest_dump) if f.endswith(".npz")}
        if nt2 != nt:
            raise SystemExit(f"REFUSED: the navtest store ({len(nt)} logs) and the navtest dump ({len(nt2)} logs) disagree: {sorted(nt ^ nt2)[:3]}")
    if not nt:
        raise SystemExit("REFUSED: empty navtest log set")
    pool = sorted((k for k in tr if k not in nt), key=lambda k: (log_key(k), k))
    hc = pool[:N]
    if len(hc) != N or set(hc) & nt:
        raise SystemExit("REFUSED: HC40 is not 40 navtrain logs disjoint from navtest")
    return sorted(hc), tr, nt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True); ap.add_argument("--navtest-store", required=True)
    ap.add_argument("--navtest-dump", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hc, tr, nt = build(a.store, a.navtest_store, a.navtest_dump or None)
    os.makedirs(a.out, exist_ok=True)
    body = ("\n".join(hc) + "\n").encode("utf-8")
    open(os.path.join(a.out, "HC40.txt"), "wb").write(body)
    sha = hashlib.sha256(body).hexdigest()
    open(os.path.join(a.out, "HC40.sha256"), "w", newline="\n").write(f"{sha} *HC40.txt\n")
    print(json.dumps({"hc40_sha256": sha, "n_logs": len(hc), "frames": sum(tr[k] for k in hc), "store_logs": len(tr), "navtest_logs": len(nt), "overlap_with_navtest": len(set(hc) & nt)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
