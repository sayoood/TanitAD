"""db_identity_compare.py -- the KEY CONTROL of the DEEPBANK read: with the T6 slot filled by lever 3's D9K dumps, the ported read must reproduce lever 3's D9K - D3K numbers EXACTLY.
Walks lever 3's result trees (RESULT_AGED.json, RESULT_FRESH_DECIDE.json, RESULT_AGED_DECIDE.json) and, for every leaf, looks up the same path in the identity read's tree with the
key/string rename D9K -> T6 applied to lever 3's side.  Numbers must be equal (== or both NaN), strings equal after the rename, lists the same length.  Subtrees that exist only in the new
tree (the beside pairs T6 - D9K) are not compared.  Writes the comparison JSON: counts, worst absolute numeric difference, and every differing path.
usage: python db_identity_compare.py --l3-aged A --new-aged A2 [--l3-fresh F --new-fresh F2] [--l3-aged-decide D --new-aged-decide D2] --out OUT.json  (rc 0 = every compared leaf exact)
SKIP = timing/provenance fields that legitimately differ (paths of the stage root, mutant marker); listed in the output.
AM5 (2026-12-02, before any T6 number): the identity read stages FOUR arms (T6 := D9K's dumps, D3K, RH, and D9K itself as the beside arm) where lever 3 staged
THREE, so the run inventory differs by construction. INVENTORY rule, checked and listed (never skipped): a field under a `runs` / `n_dumps` / `n_files` key
passes if it is exact (as every other leaf), OR if it is lever 3's inventory plus exactly the D9K beside arm: a `runs` list equal to lever 3's list renamed
(D9K -> T6) followed by exactly lever 3's D9K entries; an `n_dumps` / `n_files` count equal to lever 3's x 4 / 3 (one extra arm of three). Anything else under
those keys (and every per-run dict called `runs`) is walked and compared exactly. `note` (free text naming the card's primary) is skipped and listed."""
import argparse
import json
import math
import re
import sys

SKIP_KEYS = {"mutant", "path", "pull", "files", "stage", "wall_s", "note"}
INV_COUNT_KEYS = {"n_dumps", "n_files"}
L3_ARMS, EXTRA_ARMS = 3, 1


def inventory_ok(key, a, b):
    """AM5: the identity read's inventory against lever 3's. Pure."""
    if key == "runs":
        return isinstance(a, list) and isinstance(b, list) and b == [ren(x) for x in a] + [x for x in a if isinstance(x, str) and "D9K" in x]
    if key in INV_COUNT_KEYS:
        ok_t = lambda x: isinstance(x, int) and not isinstance(x, bool)
        return ok_t(a) and ok_t(b) and b * L3_ARMS == a * (L3_ARMS + EXTRA_ARMS)
    raise KeyError(key)


PER_RUN = re.compile(r"_s\d+$")


def inventory_accept(key, a, b, path=""):
    """AM5: True only where the exact comparison would FAIL and the AM5 inventory rule holds (a `runs` LIST or an int count), and never under a per-run
    key (a path segment ending in _s<seed>, e.g. /restriction/I10D9K_RR50E1P30_s0/n_files): a per-run count is one run's, so it stays exact. Pure."""
    if any(PER_RUN.search(seg) for seg in path.split("/") if seg):
        return False
    if key == "runs" and isinstance(a, list):
        return [ren(x) for x in a] != b and inventory_ok(key, a, b)
    if key in INV_COUNT_KEYS and isinstance(a, int) and not isinstance(a, bool):
        return a != b and inventory_ok(key, a, b)
    return False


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
            if inventory_accept(k, v, b[nk], path):
                st["n"] += 1
                st["equal"] += 1
                st.setdefault("inventory", []).append({"path": path + "/" + k, "l3": v, "new": b[nk]})
                continue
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
