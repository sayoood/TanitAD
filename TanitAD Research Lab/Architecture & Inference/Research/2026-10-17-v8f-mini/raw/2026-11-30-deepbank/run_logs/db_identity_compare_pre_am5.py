"""db_identity_compare.py -- the KEY CONTROL of the DEEPBANK read: with the T6 slot filled by lever 3's D9K dumps, the ported read must reproduce lever 3's D9K - D3K numbers EXACTLY.
Walks lever 3's result trees (RESULT_AGED.json, RESULT_FRESH_DECIDE.json, RESULT_AGED_DECIDE.json) and, for every leaf, looks up the same path in the identity read's tree with the
key/string rename D9K -> T6 applied to lever 3's side.  Numbers must be equal (== or both NaN), strings equal after the rename, lists the same length.  Subtrees that exist only in the new
tree (the beside pairs T6 - D9K) are not compared.  Writes the comparison JSON: counts, worst absolute numeric difference, and every differing path.
usage: python db_identity_compare.py --l3-aged A --new-aged A2 [--l3-fresh F --new-fresh F2] [--l3-aged-decide D --new-aged-decide D2] --out OUT.json  (rc 0 = every compared leaf exact)
SKIP = timing/provenance fields that legitimately differ (paths of the stage root, mutant marker); listed in the output."""
import argparse
import json
import math
import sys

SKIP_KEYS = {"mutant", "path", "pull", "files", "stage", "wall_s"}


def ren(x):
    return x.replace("D9K", "T6") if isinstance(x, str) else x


def walk(a, b, path, st):
    if isinstance(a, dict):
        if not isinstance(b, dict):
            st["diff"].append({"path": path, "why": f"type {type(b).__name__} vs dict"}); return
        for k, v in a.items():
            if k in SKIP_KEYS:
                st["skipped"].append(path + "/" + k); continue
            nk = ren(k)
            if nk not in b:
                st["diff"].append({"path": path + "/" + k, "why": f"key {nk} missing in the new read"}); continue
            walk(v, b[nk], path + "/" + k, st)
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            st["diff"].append({"path": path, "why": f"list length {len(a)} vs {len(b) if isinstance(b, list) else type(b).__name__}"}); return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", st)
    elif isinstance(a, bool) or a is None:
        st["n"] += 1
        if a != b:
            st["diff"].append({"path": path, "l3": a, "new": b})
        else:
            st["equal"] += 1
    elif isinstance(a, (int, float)):
        st["n"] += 1
        if isinstance(b, (int, float)) and not isinstance(b, bool) and (a == b or (math.isnan(a) and math.isnan(b))):
            st["equal"] += 1
        else:
            d = abs(a - b) if isinstance(b, (int, float)) and not isinstance(b, bool) else None
            st["diff"].append({"path": path, "l3": a, "new": b, "abs_diff": d})
            if d is not None and (st["worst"] is None or d > st["worst"]["abs_diff"]):
                st["worst"] = {"path": path, "l3": a, "new": b, "abs_diff": d}
    else:
        st["n"] += 1
        if ren(a) == b:
            st["equal"] += 1
        else:
            st["diff"].append({"path": path, "l3": a, "new": b})


def compare(l3, new):
    st = {"n": 0, "equal": 0, "diff": [], "skipped": [], "worst": None}
    walk(l3, new, "", st)
    return st


def main():
    ap = argparse.ArgumentParser()
    for n in ("aged", "fresh", "aged-decide"):
        ap.add_argument(f"--l3-{n}")
        ap.add_argument(f"--new-{n}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ld = lambda p: json.load(open(p, encoding="utf-8"))
    res, ok = {}, True
    for n in ("aged", "fresh", "aged-decide"):
        l3, nw = getattr(a, "l3_" + n.replace("-", "_")), getattr(a, "new_" + n.replace("-", "_"))
        if not l3 or not nw:
            continue
        st = compare(ld(l3), ld(nw))
        st.update(l3_file=l3, new_file=nw, exact=(not st["diff"] and st["n"] > 0))
        st["n_diff"] = len(st["diff"])
        st["diff"] = st["diff"][:200]
        res[n] = st
        ok &= st["exact"]
    res["ALL_EXACT"] = bool(ok and res)
    json.dump(res, open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps({k: ({x: v[x] for x in ("n", "equal", "n_diff", "exact", "worst")} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))
    return 0 if res["ALL_EXACT"] else 1


if __name__ == "__main__":
    sys.exit(main())
