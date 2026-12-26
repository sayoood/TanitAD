#!/usr/bin/env python3
"""t7_tree.py -- tree identity checks for T7. CPU, seconds.
  recov : C:/Users/Admin/deepbank/tree_recov == F:/TanitAD-scratch/rollhist/recov/tree_recov blob by blob (and the card's five edited-file sha256 prefixes), no extra file
  base  : C:/Users/Admin/deepbank/tree_base97 == `git ls-tree -r 97fe0a56 stack taniteval` of the mirror (blob by blob; the one eval-grid file of the commit outside them is read too), no extra file
Writes kit7/TREE_OK.json. usage: t7_tree.py [recov|base ...]"""
import hashlib, json, os, subprocess, sys, time

KIT7 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
RECOV_C = "C:/Users/Admin/deepbank/tree_recov"
RECOV_F = "F:/TanitAD-scratch/rollhist/recov/tree_recov"
BASE_C = "C:/Users/Admin/deepbank/tree_base97"
COMMIT = "97fe0a56767320dbc5f4b823d67fb07a3209a745"
GIT = ["git", "--git-dir", "C:/Users/Admin/tanitad-push/.git"]
EDITED_PREFIX = {"stack/tanitad/data/v8f_recovery.py": "af0add3f", "stack/tanitad/data/v8f_dagger.py": "8d5d3217", "stack/scripts/v8f_mini_train.py": "bc0847b6",
                 "stack/tests/test_v8f_kinlab.py": "be1ac23f", "stack/tests/test_v8f_recov_v1.py": "4cd61398"}


def sha256f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def blob(p):
    d = open(p, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()


def walk(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in ("__pycache__", ".pytest_cache")]
        for f in fn:
            if f.endswith(".pyc"):
                continue
            full = os.path.join(dp, f)
            out[os.path.relpath(full, root).replace("\\", "/")] = full
    return out


def check_recov():
    a, b = walk(RECOV_C), walk(RECOV_F)
    bad = [("missing", r) for r in b if r not in a] + [("extra", r) for r in a if r not in b] + [("differs", r) for r in b if r in a and blob(a[r]) != blob(b[r])]
    ed = {r: (sha256f(RECOV_C + "/" + r)[:8], p) for r, p in EDITED_PREFIX.items()}
    bad += [("edited_prefix", r) for r, (got, want) in ed.items() if got != want]
    stray = [r for r in a if r.endswith((".pyc",)) or "__pycache__" in r]
    return {"tree": RECOV_C, "source": RECOV_F, "n_files": len(a), "n_source": len(b), "bad": bad[:10], "edited_sha256_prefixes": {r: g for r, (g, _) in ed.items()}, "ok": not bad and not stray and len(a) == len(b)}


def check_base():
    EVAL_GRID = "TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw/eval_grid_windows.json"
    out = subprocess.run(GIT + ["ls-tree", "-r", COMMIT, "stack", "taniteval", EVAL_GRID], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    want = {}
    for ln in out.splitlines():
        meta, path = ln.split("\t", 1)
        want[path] = meta.split()[2]
    have = walk(BASE_C)
    bad = []
    for p, h in want.items():
        if p not in have:
            bad.append(("missing", p))
        elif blob(have[p]) != h:
            bad.append(("differs", p))
    extra = sorted(set(have) - set(want))
    # the T6 tree (tree_db) = 97fe0a56 + the DEEPBANK bank-generator patch (--ticks) in this ONE script: the base of record of T6's launch gate. Any other difference is refused.
    known = [("differs", "stack/scripts/v8f_dagger_bank.py")]
    unexpected = [b for b in bad if tuple(b) not in known]
    db = walk("C:/Users/Admin/deepbank/tree_db")
    same_as_tree_db = all(r in db and blob(db[r]) == blob(have[r]) for r in have)
    return {"tree": BASE_C, "commit": COMMIT, "n_expected": len(want), "n_files": len(have), "bad_vs_commit": bad[:10], "known_deviation": "stack/scripts/v8f_dagger_bank.py (DEEPBANK --ticks patch, in tree_db)",
            "bad": unexpected[:10], "extra": extra[:10], "equals_tree_db_blob_by_blob": same_as_tree_db, "ok": not unexpected and not extra and len(have) == len(want) and same_as_tree_db}


def main():
    which = sys.argv[1:] or ["recov", "base"]
    res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if "recov" in which:
        res["recov"] = check_recov()
    if "base" in which:
        res["base"] = check_base()
    json.dump(res, open(KIT7 + "/TREE_OK.json", "w"), indent=1)
    print(json.dumps(res)[:1800])
    ok = all(res[k]["ok"] for k in which)
    print("ZZ T7 TREE", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
