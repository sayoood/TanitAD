"""bs_block_manifest.py write|check -- sha256 manifest of the B-s rollout files (next_recov/bsr/out/t1), reused as the beside pair BS4 - BS (PREREG_L2_BS4)."""
import hashlib, json, os, sys
ROOT = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsr/out/t1"
OUT = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2/BS_BLOCK_MANIFEST.json"
files = {}
for r, d, fs in os.walk(ROOT):
    d.sort()
    for f in sorted(fs):
        p = os.path.join(r, f)
        files[os.path.relpath(p, ROOT).replace("\\", "/")] = [os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest()]
block = hashlib.sha256("\n".join(f"{k} {v[0]} {v[1]}" for k, v in sorted(files.items())).encode()).hexdigest()
if sys.argv[1] == "write":
    assert not os.path.exists(OUT)
    json.dump({"root": ROOT, "n_files": len(files), "block_sha256": block, "files": files}, open(OUT, "w", newline="\n"), indent=0)
    print("wrote", len(files), block)
else:
    ref = json.load(open(OUT))["block_sha256"]
    print("EQUAL" if ref == block else "DIFFERENT", block); sys.exit(ref != block)
