#!/usr/bin/env python3
"""t7_argv.py -- the two recov_v1 arm argvs (T7_s0, T7_s1) and their control (card PREREG_RECOV_V1 + AM1, section "Arm").
T7_sK = T6_sK's argv of record (<root>/runs/T6_sK/argv.json) with exactly: --out -> <root>/runs/T7_sK/train, and two flags APPENDED:
  --dagger-label recov_v1  --dagger-label-cache C:/Users/Admin/deepbank/recov_cache/sK_recov_v1.npz
Nothing else moves (same banks, dose 0.1, 3,000 steps, seed, init).  Reuses db_argv (T6's own rule) for the T6 side.
usage: t7_argv.py render [--root C:/Users/Admin/lever3] | verify [--root ...] | selftest"""
import argparse, json, os, sys

sys.dont_write_bytecode = True
KIT7 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit2")
import db_argv as DBA  # noqa: E402

ROOT_DEFAULT = DBA.ROOT_DEFAULT
DB_ROOT = DBA.DB_ROOT
ARMS = ("T7_s0", "T7_s1")
LABEL = "recov_v1"
ALLOWED_DIFF = ("--out", "--dagger-label", "--dagger-label-cache")


def seed_of(arm):
    return arm.split("_s")[1]


def t6_of(arm):
    return f"T6_s{seed_of(arm)}"


def cache_path(arm):
    return f"{DB_ROOT}/recov_cache/s{seed_of(arm)}_{LABEL}.npz"


def out_path(arm, root=ROOT_DEFAULT):
    return f"{root}/runs/{arm}/train"


def argv_path(arm, root=ROOT_DEFAULT):
    return f"{root}/runs/{arm}/argv.json"


def load_t6(arm, root=ROOT_DEFAULT):
    return json.load(open(DBA.argv_path(t6_of(arm), root)))["argv"]


def render(arm, root=ROOT_DEFAULT, t6=None):
    t = list(t6 if t6 is not None else load_t6(arm, root))
    t[t.index("--out") + 1] = out_path(arm, root)
    return t + ["--dagger-label", LABEL, "--dagger-label-cache", cache_path(arm)]


def verify_one(arm, toks, root=ROOT_DEFAULT, t6=None):
    """problems of one T7 argv vs its T6 pair; [] = pass. Exactly --out, --dagger-label, --dagger-label-cache differ; T6's own rule holds on the rest."""
    toks = [str(x) for x in toks]
    t6 = [str(x) for x in (t6 if t6 is not None else load_t6(arm, root))]
    bad = []
    if arm not in ARMS:
        return [f"{arm!r} is not a T7 arm"]
    # T6 side: its own control b4 (bank path, template, steps, seed ...)
    bad += [f"T6 pair: {x}" for x in DBA.verify_one(t6_of(arm), t6, root)]
    # the T7 argv without its two appended flags must equal T6's but --out
    for f in ("--dagger-label", "--dagger-label-cache"):
        if toks.count(f) != 1:
            bad.append(f"{f} appears {toks.count(f)} times in the T7 argv, expected 1")
        if f in t6:
            bad.append(f"the T6 pair already names {f}")
    if bad:
        return bad
    base = list(toks)
    for f in ("--dagger-label", "--dagger-label-cache"):
        i = base.index(f)
        del base[i:i + 2]
    if len(base) != len(t6):
        return [f"token count without the label flags {len(base)} != T6's {len(t6)}"]
    for i, (x, y) in enumerate(zip(base, t6)):
        if x != y and not (i > 0 and t6[i - 1] == "--out"):
            bad.append(f"token {i} {x!r} differs from T6's {y!r} (only --out, --dagger-label, --dagger-label-cache may differ)")
    g = lambda f: toks[toks.index(f) + 1] if f in toks else None
    if g("--out") != out_path(arm, root):
        bad.append(f"--out {g('--out')!r}, expected {out_path(arm, root)!r}")
    if g("--dagger-label") != LABEL:
        bad.append(f"--dagger-label {g('--dagger-label')!r}, expected {LABEL!r}")
    if g("--dagger-label-cache") != cache_path(arm):
        bad.append(f"--dagger-label-cache {g('--dagger-label-cache')!r}, expected {cache_path(arm)!r}")
    if g("--dagger-p") != "0.1":
        bad.append(f"--dagger-p {g('--dagger-p')!r}, the card's only dose is 0.1")
    if g("--steps") != "3000":
        bad.append(f"--steps {g('--steps')!r}, expected 3000")
    return bad


def cmd_render(a):
    for arm in ARMS:
        t = render(arm, a.root)
        bad = verify_one(arm, t, a.root)
        if bad:
            print(f"REFUSED {arm}: {bad}")
            return 1
        p = argv_path(arm, a.root)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump({"argv": t}, open(p, "w"), indent=1)
        print("wrote", p)
    return 0


def cmd_verify(a):
    n_bad = 0
    for arm in ARMS:
        p = argv_path(arm, a.root)
        if not os.path.isfile(p):
            print(f"MISSING {p}")
            n_bad += 1
            continue
        bad = verify_one(arm, json.load(open(p))["argv"], a.root)
        print(f"{arm}: {'PASS' if not bad else 'FAIL ' + '; '.join(bad)}")
        n_bad += bool(bad)
    print("ZZ T7 ARGV", "PASS" if not n_bad else "FAIL")
    return 1 if n_bad else 0


def cmd_selftest(a=None):
    res = {}
    for arm in ARMS:
        good = render(arm)
        res[f"{arm}:clean"] = verify_one(arm, good) == []
        def setf(f, v):
            t = list(good); t[t.index(f) + 1] = v; return t
        muts = {
            "t6_argv_under_t7_name": load_t6(arm)[:], "label_human": setf("--dagger-label", "human"), "label_other": setf("--dagger-label", "kin_v1"),
            "cache_other_seed": setf("--dagger-label-cache", cache_path(f"T7_s{1 - int(seed_of(arm))}")), "second_flag": setf("--lr", "2e-4"),
            "dose": setf("--dagger-p", "0.3"), "steps": setf("--steps", "9000"), "seed": setf("--seed", "7"), "extra_flag": list(good) + ["--w-field", "2.0"],
            "dropped_label_cache": good[:-2], "out_is_t6": setf("--out", out_path(t6_of(arm))), "bank": setf("--dagger-bank", f"{ROOT_DEFAULT}/bank/s{seed_of(arm)}"),
        }
        for k, m in muts.items():
            res[f"{arm}:mut_{k}_refused"] = bool(verify_one(arm, m))
    ok = all(res.values())
    print(json.dumps(res, indent=1))
    print("ZZ T7 ARGV SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "verify", "selftest"])
    ap.add_argument("--root", default=ROOT_DEFAULT)
    a = ap.parse_args()
    return {"render": cmd_render, "verify": cmd_verify, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
