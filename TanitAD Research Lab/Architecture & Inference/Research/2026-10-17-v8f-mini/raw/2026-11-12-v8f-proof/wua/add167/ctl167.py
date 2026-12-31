"""ctl167.py -- card ADD167 control kS: the six state files' sha256 equal their banked npz_sha256 (before and after the chain).
  python -I ctl167.py before|after   -> C:/Users/Admin/wua_work/add167/KS_<tag>.json
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
W = "C:/Users/Admin/wua_work"
CORP = {"pool400": f"{W}/pool400/ext", "eval141": f"{W}/ext"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


tag = sys.argv[1]
out = {}
for c, ext in CORP.items():
    for s in (0, 1, 2):
        got, want = sha(f"{ext}/WUA_RH_s{s}.npz"), json.load(open(f"{ext}/WUA_RH_s{s}.json"))["npz_sha256"]
        out[f"{c}/s{s}"] = {"sha256": got, "banked": want, "equal": got == want}
out["PASS"] = all(v["equal"] for v in out.values())
os.makedirs(f"{W}/add167", exist_ok=True)
json.dump(out, open(f"{W}/add167/KS_{tag}.json", "w"), indent=1)
print("kS", tag, out["PASS"])
sys.exit(0 if out["PASS"] else 1)
