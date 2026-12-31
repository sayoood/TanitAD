#!/usr/bin/env python3
"""verify_pull_a189.py -- DEV BOX, CPU. Checks a pulled ADD189 token folder: 141 clip files named as the E0 eval manifest, each {'clip','pool4x10'} with the E0 dtype and shape, md5 / bytes equal to the
A189_E1_TOKENS.json the re-encode wrote, no recorded failure, LoRA sha256 = the pin, and the distance to the E0 cache (relative L2 of the fp8 values) between 0.10 and 0.60 (ADD176 measured 0.3917 on this
route; E0 itself would read 0.0). Prints the numbers and exits 0 / 1. Usage: python -I verify_pull_a189.py <folder> [--e0 <E0 eval cache>]"""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
LORA_SHA = "a13d99db565b4fd19ee6b7f585296c5b6031da2e5f3dd529c48da30e4122df42"
E0 = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval"
REL_LO, REL_HI, REL_ADD176 = 0.10, 0.60, 0.3917


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify(folder, e0=E0, n_expected=141):
    import numpy as np
    import torch
    rows = [json.loads(x) for x in open(f"{e0}/manifest.jsonl", encoding="utf-8") if x.strip()]
    prob = []
    if len(rows) != n_expected:
        prob.append(f"E0 manifest has {len(rows)} rows")
    idf = f"{folder}/A189_E1_TOKENS.json"
    if not os.path.isfile(idf):
        return {"ok": False, "problems": ["no A189_E1_TOKENS.json"]}
    meta = json.load(open(idf, encoding="utf-8"))
    if meta.get("lora_sha256") != LORA_SHA:
        prob.append("LoRA sha256 differs from the pin")
    if meta.get("fails") or meta.get("n_ok") != n_expected or meta.get("n_rows") != n_expected:
        prob.append(f"re-encode record: n_ok {meta.get('n_ok')} n_rows {meta.get('n_rows')} fails {len(meta.get('fails') or [])}")
    sd = sr = 0.0
    for r in rows:
        c = r["clip"]; p = f"{folder}/{c}.pt"
        if not os.path.isfile(p):
            prob.append(f"missing {c}"); continue
        rec = (meta.get("files") or {}).get(c, {})
        if md5(p) != rec.get("md5") or os.path.getsize(p) != rec.get("bytes"):
            prob.append(f"md5/bytes differ from the record: {c}"); continue
        x = torch.load(p, map_location="cpu", weights_only=True)["pool4x10"]
        y = torch.load(f"{e0}/clips/{c}.pt", map_location="cpu", weights_only=True)["pool4x10"]
        if x.dtype != y.dtype or tuple(x.shape) != tuple(y.shape):
            prob.append(f"{c}: {x.dtype}{tuple(x.shape)} vs E0 {y.dtype}{tuple(y.shape)}"); continue
        a = x.float().numpy().astype(np.float64); b = y.float().numpy().astype(np.float64)
        if not np.isfinite(a).all():
            prob.append(f"{c}: non-finite tokens"); continue
        sd += float(((a - b) ** 2).sum()); sr += float((b ** 2).sum())
    rel = (sd ** 0.5) / (sr ** 0.5) if sr > 0 else None
    if rel is None or not (REL_LO <= rel <= REL_HI):
        prob.append(f"relative L2 to E0 {rel} outside [{REL_LO}, {REL_HI}]")
    return {"ok": not prob, "problems": prob[:10], "n_problems": len(prob), "rel_l2_vs_e0": rel, "add176_measured": REL_ADD176}


if __name__ == "__main__":
    a = sys.argv[1:]
    e0 = a[a.index("--e0") + 1] if "--e0" in a else E0
    r = verify(a[0], e0)
    print(json.dumps(r)); sys.exit(0 if r["ok"] else 1)
