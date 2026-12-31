#!/usr/bin/env python3
"""add176_finish.py -- card ADD176: assemble the INT cache's manifest.jsonl and meta.json from the encode ledgers, after the clips are written.

  python add176_finish.py --int-cache <dir> --union <cache_union dir> --encoder E1_s0 --lora <lora_head file> --ledgers <encode ledger jsonl>... [--hybrid]
The manifest keeps cache_union's rows in order; only md5 / bytes (the INT FILE's own) change and each replaced clip gets an ``int`` record. --hybrid (the smoke): clips without
an INT file are symlinked to cache_union's file and keep their row unchanged. Without --hybrid every clip must have an INT file. Writes INT_MANIFEST_SHA.json (manifest sha256).
"""
import argparse, json, os, sys
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import add176_core as K


def build(int_cache, union, encoder, lora, ledgers, hybrid=False):
    rows = K.read_manifest(f"{union}/train/manifest.jsonl")
    written = {}
    for lg in ledgers:
        for x in open(lg):
            if x.strip():
                r = json.loads(x)
                if r.get("status") == "OK" and r.get("int_file"):
                    written[r["clip"]] = r["int_file"]
    clips_dir = f"{int_cache}/train/clips"
    out = []
    info = {"encoder": encoder, "lora_sha256": K.sha256_file(lora) if lora else "none"}
    for r in rows:
        c = r["clip"]
        if c in written:
            if not os.path.isfile(f"{clips_dir}/{c}.pt"):
                raise FileNotFoundError(f"ledger says {c} is written but the file is missing")
            out += K.int_manifest([r], {c: written[c]}, info)
        elif hybrid:
            os.makedirs(clips_dir, exist_ok=True)
            link = f"{clips_dir}/{c}.pt"
            if not os.path.lexists(link):
                os.symlink(f"{union}/train/clips/{c}.pt", link)
            out.append(dict(r))
        else:
            raise KeyError(f"clip {c} has no INT file (use --hybrid for the smoke)")
    mp = f"{int_cache}/train/manifest.jsonl"
    with open(mp + ".part", "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    os.replace(mp + ".part", mp)
    meta = json.load(open(f"{union}/train/meta.json"))
    meta["int"] = {"card": "ADD176", "encoder": encoder, "lora_sha256": info["lora_sha256"], "replaced_field": "pool4x10", "n_replaced": len(written), "hybrid": bool(hybrid),
                   "note": "every other field and the clip list are cache_union's; md5/bytes in the manifest describe the INT files"}
    json.dump(meta, open(f"{int_cache}/train/meta.json", "w"), indent=1)
    res = {"manifest": mp, "manifest_sha256": K.sha256_file(mp), "n_rows": len(out), "n_replaced": len(written), "hybrid": bool(hybrid), "finished": K.stamp()}
    json.dump(res, open(f"{int_cache}/INT_MANIFEST_SHA.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--int-cache", required=True); ap.add_argument("--union", required=True); ap.add_argument("--encoder", required=True)
    ap.add_argument("--lora", default=None); ap.add_argument("--ledgers", nargs="+", required=True); ap.add_argument("--hybrid", action="store_true")
    a = ap.parse_args()
    print(json.dumps(build(a.int_cache, a.union, a.encoder, a.lora, a.ledgers, a.hybrid)))
