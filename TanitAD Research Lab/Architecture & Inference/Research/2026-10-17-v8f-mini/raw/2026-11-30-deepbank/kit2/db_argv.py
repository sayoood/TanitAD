#!/usr/bin/env python3
"""db_argv.py -- the two DEEPBANK arm argvs (T6_s0, T6_s1) and their control b4 (card PREREG_V8F_DEEPBANK_DRAFT section 2).
T6_sK = lever 3's D3K_sK argv EXACTLY, except two tokens: --dagger-bank = C:/Users/Admin/deepbank/bank/sK and --dagger-bank-sha256 = the sha256 of that bank.json.
Reuses l3_argv (templates, path table, verify_one); verify = D3K_sK's rule with the bank path swapped for the deepbank one.
usage: db_argv.py render --bank-sha0 HEX --bank-sha1 HEX [--root C:/Users/Admin/lever3] | verify [--root ...] | selftest"""
import argparse, json, os, sys

sys.dont_write_bytecode = True
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
if L3KIT not in sys.path:
    sys.path.append(L3KIT)
import l3_argv as A  # noqa: E402

KIT = A.KIT                       # lever 3's kit: the templates live in KIT/inputs
ROOT_DEFAULT = A.ROOT_DEFAULT
DB_ROOT = "C:/Users/Admin/deepbank"
P10, V9_MD5, PATH_FLAGS, paths, tmpl = A.P10, A.V9_MD5, A.PATH_FLAGS, A.paths, A.tmpl
ARMS = ("T6_s0", "T6_s1")


def seed_of(arm):
    return arm.split("_s")[1]


def bank_dir(arm):
    return f"{DB_ROOT}/bank/s{seed_of(arm)}"


def render(arm, bank_sha, root=ROOT_DEFAULT):
    t = A.render(arm, bank_sha, root)                    # arm name only feeds seed / --out; T6 is not D9K, so steps stay 3000
    t[t.index("--dagger-bank") + 1] = bank_dir(arm)
    return t


def verify_one(arm, toks, root=ROOT_DEFAULT, bank_sha=None):
    """control b4 for T6: D3K's rule (l3_argv.verify_one) with --dagger-bank == the deepbank path; [] = pass"""
    toks = list(toks)
    if "--dagger-bank" not in toks:
        return ["--dagger-bank missing"]
    i = toks.index("--dagger-bank") + 1
    bad = []
    if toks[i] != bank_dir(arm):
        bad.append(f"--dagger-bank {toks[i]!r}, expected {bank_dir(arm)!r}")
    shim = list(toks)
    shim[i] = f"{root}/bank/s{seed_of(arm)}"             # let l3_argv check everything else
    return bad + A.verify_one(arm, shim, root, bank_sha)


def argv_path(arm, root):
    return f"{root}/runs/{arm}/argv.json"


def pair_diff_problems(arm, toks, d3k_toks):
    """T6_sK vs D3K_sK: the tokens differ in --out, --dagger-bank and --dagger-bank-sha256 only"""
    bad = []
    if len(toks) != len(d3k_toks):
        return [f"token count {len(toks)} != D3K's {len(d3k_toks)}"]
    ok = {"--out", "--dagger-bank", "--dagger-bank-sha256"}
    for i, (x, y) in enumerate(zip(toks, d3k_toks)):
        if x != y and not (i > 0 and toks[i - 1] in ok):
            bad.append(f"token {i} {x!r} differs from D3K's {y!r}")
    return bad


def cmd_render(a):
    shas = {0: a.bank_sha0, 1: a.bank_sha1}
    for arm in ARMS:
        seed = int(seed_of(arm))
        t = render(arm, shas[seed], a.root)
        bad = verify_one(arm, t, a.root, shas[seed])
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
        toks = json.load(open(p))["argv"]
        bad = verify_one(arm, toks, a.root)
        d = argv_path(f"D3K_s{seed_of(arm)}", a.root)
        if os.path.isfile(d):
            bad += pair_diff_problems(arm, toks, json.load(open(d))["argv"])
        else:
            bad.append(f"no D3K argv at {d} to compare")
        print(f"{arm}: {'PASS' if not bad else 'FAIL ' + '; '.join(bad)}")
        n_bad += bool(bad)
    print("ZZ DB ARGV", "PASS" if not n_bad else "FAIL")
    return 1 if n_bad else 0


def cmd_selftest(a=None):
    sha = "ab" * 32
    res = {}
    for arm in ARMS:
        good = render(arm, sha)
        res[f"{arm}:clean"] = verify_one(arm, good, bank_sha=sha) == []
        def setf(f, v):
            t = list(good); t[t.index(f) + 1] = v; return t
        muts = {
            "lr": setf("--lr", "2e-4"), "batch": setf("--batch", "32"), "steps": setf("--steps", "9000"),
            "md5": setf("--v9-train-md5", "0" * 32), "seed": setf("--seed", "7"), "dagger_p": setf("--dagger-p", "0.3"),
            "warmup": setf("--warmup", "300"), "extra_flag": list(good) + ["--w-field", "2.0"],
            "dropped_flag": [x for x in good if x != "--detach-upper"], "readout": setf("--dagger-bank-readout", "causal_g1"),
            "bank_is_lever3": setf("--dagger-bank", f"{ROOT_DEFAULT}/bank/s{seed_of(arm)}"),
            "bank_other_seed": setf("--dagger-bank", f"{DB_ROOT}/bank/s{1 - int(seed_of(arm))}"),
            "bad_sha": setf("--dagger-bank-sha256", "xyz"),
        }
        for k, m in muts.items():
            res[f"{arm}:mut_{k}_refused"] = bool(verify_one(arm, m, bank_sha=sha))
    ok = all(res.values())
    print(json.dumps(res, indent=1))
    print("ZZ DB ARGV SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "verify", "selftest"])
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--bank-sha0")
    ap.add_argument("--bank-sha1")
    a = ap.parse_args()
    return {"render": cmd_render, "verify": cmd_verify, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
