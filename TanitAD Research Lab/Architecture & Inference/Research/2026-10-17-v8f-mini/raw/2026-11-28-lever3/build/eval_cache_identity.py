"""eval_cache_identity.py -- card PREREG_V8F_LEVER3_V2 section 5: name the eval cache of row 206's RH rollouts by content.
Row 206 (card ADD140) ran on box 2 with --eval-cache D:/tanitad/cache (box2_dry.out of card ADD139). The lever-3 reads run on the dev box
with E:/Projects/TanitAD-artifacts/sfresh_inputs/cache. This script, on the dev box:
  * re-reads every eval clip: size and md5 must equal its manifest row (planted arm: a manifest row with one md5 digit changed must FAIL);
  * writes per-clip sha256 lines and the cache digest = sha256 over the sorted lines "clip sha256\n";
  * with --box2 FILE (Get-FileHash output from box 2, lines "SHA256 path"), compares per-clip sha256: every clip must be equal.
usage: eval_cache_identity.py --out OUT.json [--box2 box2_hashes.txt]"""
import argparse, hashlib, json, os, sys

EV = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval"
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--box2")
a = ap.parse_args()


def hashes(p):
    m, s = hashlib.md5(), hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            m.update(b); s.update(b)
    return m.hexdigest(), s.hexdigest()


rows = [json.loads(x) for x in open(EV + "/manifest.jsonl", encoding="utf-8") if x.strip()]
bad, sha = [], {}
for r in rows:
    p = f"{EV}/{r['file']}"
    if not os.path.isfile(p) or os.path.getsize(p) != r["bytes"]:
        bad.append(f"{r['clip']}: missing or size differs"); continue
    md5, s = hashes(p)
    if md5 != r["md5"]:
        bad.append(f"{r['clip']}: md5 differs from manifest"); continue
    sha[r["clip"]] = s
# planted arm: the same comparison with one manifest md5 changed must flag exactly that clip
r0 = dict(rows[0]); r0["md5"] = ("0" if r0["md5"][0] != "0" else "1") + r0["md5"][1:]
planted_flags = hashes(f"{EV}/{r0['file']}")[0] != r0["md5"]
lines = "".join(f"{c} {sha[c]}\n" for c in sorted(sha))
rec = {"eval_dir": EV, "n_manifest": len(rows), "n_ok": len(sha), "n_bad": len(bad), "bad": bad[:20],
       "planted_md5_arm_flags": planted_flags,
       "manifest_sha256": hashlib.sha256(open(EV + "/manifest.jsonl", "rb").read()).hexdigest(),
       "meta_sha256": hashlib.sha256(open(EV + "/meta.json", "rb").read()).hexdigest(),
       "clip_digest_sha256": hashlib.sha256(lines.encode()).hexdigest(), "clips": sha}
ok = not bad and len(sha) == len(rows) == 141 and planted_flags
if a.box2:
    b2 = {}
    for ln in open(a.box2, encoding="utf-8-sig", errors="replace"):
        parts = ln.strip().split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            b2[os.path.basename(parts[-1].replace("\\", "/"))[:-3]] = parts[0].lower()
    diff = [c for c in sha if b2.get(c) != sha[c]]
    rec.update({"box2_n": len(b2), "box2_n_differ": len(diff), "box2_differ_first": diff[:20],
                "box2_extra": sorted(set(b2) - set(sha))[:20]})
    ok = ok and not diff and len(b2) == len(sha)
rec["verdict"] = "PASS" if ok else "FAIL"
json.dump(rec, open(a.out, "w"), indent=1)
print(rec["verdict"], {k: v for k, v in rec.items() if k != "clips"})
sys.exit(0 if ok else 1)
