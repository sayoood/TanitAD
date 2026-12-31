#!/usr/bin/env python3
"""add176_c5.py -- card ADD176 control c5 (identity): INT's cache differs from cache_union only in pool4x10, checked per clip (digest over dtype + shape + bytes of every field)
and by the INT manifest (clip list/order and every field but md5/bytes/int equal to cache_union's; md5 of each INT file equals its manifest row).
  python add176_c5.py --union <cache_union dir> --int-cache <dir> --out <json> [--clips <file>] [--skip-symlinks]
Exit 0 = PASS. --skip-symlinks (the smoke's hybrid cache): clips that are symlinks to cache_union are identical by construction and skipped. Reports clips whose pool4x10 is unchanged."""
import argparse, json, os, sys
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import add176_core as K


def run(union, int_cache, clips=None, skip_symlinks=False):
    mu, mi = f"{union}/train/manifest.jsonl", f"{int_cache}/train/manifest.jsonl"
    rows = {r["clip"]: r for r in K.read_manifest(mi)}
    todo = clips or list(rows)
    res = {"manifest": K.c5_manifest_check(mu, mi), "n": 0, "failed": [], "md5_mismatch": [], "pool_unchanged": [], "skipped_symlinks": 0}
    for c in todo:
        dst = f"{int_cache}/train/clips/{c}.pt"
        if skip_symlinks and os.path.islink(dst):
            res["skipped_symlinks"] += 1; continue
        r = K.c5_check_clip(f"{union}/train/clips/{c}.pt", dst)
        res["n"] += 1
        if not r["ok"]:
            res["failed"].append({"clip": c, "problems": r["problems"]})
        if "pool4x10" not in r["differing"]:
            res["pool_unchanged"].append(c)
        if K.md5_file(dst) != rows[c]["md5"]:
            res["md5_mismatch"].append(c)
    res["PASS"] = bool(res["manifest"]["ok"] and not res["failed"] and not res["md5_mismatch"])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--union", required=True); ap.add_argument("--int-cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--clips", default=None); ap.add_argument("--skip-symlinks", action="store_true")
    a = ap.parse_args()
    cl = [x.strip() for x in open(a.clips) if x.strip()] if a.clips else None
    r = run(a.union, a.int_cache, cl, a.skip_symlinks)
    r["pool_unchanged"] = {"n": len(r["pool_unchanged"]), "first": r["pool_unchanged"][:5]}
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps({k: r[k] for k in ("PASS", "n", "skipped_symlinks")}))
    sys.exit(0 if r["PASS"] else 1)
