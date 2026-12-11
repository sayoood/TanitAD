#!/usr/bin/env python3
"""t9_argv.py -- the two high-dose speed_v1 arm argvs (T9_s0, T9_s1) (PREREG_DOSE, "Arms").
T9_sK = T8_sK's argv of record (<root>/runs/T8_sK/argv.json) with EXACTLY two changes: --out -> <root>/runs/T9_sK/train, and --dagger-p 0.5 in place of 0.1.
Nothing else moves (same bank, label speed_v1, 3,000 steps, seed, init, union, gate, readout). A diff check refuses anything else: the set of differing tokens must be exactly {--out value, --dagger-p value}.
T8's own argv rule (kit8/t8_argv.verify_one, imported read only) is run on the T8 side first.
usage: t9_argv.py render [--root C:/Users/Admin/lever3] [--out-dir DIR] | verify [--root ...] [--out-dir DIR] | selftest
render writes <root>/runs/T9_sK/argv.json (default; creates the run folder) or, with --out-dir, only DIR/argv_T9_sK.json (a trial render, the run folders untouched)."""
import argparse, json, os, sys

sys.dont_write_bytecode = True
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit8")
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit2")
import t8_argv as T8A  # noqa: E402  (kit8, read only)
import db_argv as DBA  # noqa: E402

ROOT_DEFAULT = DBA.ROOT_DEFAULT
ARMS = ("T9_s0", "T9_s1")
LABEL = "speed_v1"
DOSE = "0.5"
T8_DOSE = "0.1"
ALLOWED_DIFF = ("--out", "--dagger-p")


def seed_of(arm):
    return arm.split("_s")[1]


def t8_of(arm):
    return f"T8_s{seed_of(arm)}"


def out_path(arm, root=ROOT_DEFAULT):
    return f"{root}/runs/{arm}/train"


def argv_path(arm, root=ROOT_DEFAULT):
    return f"{root}/runs/{arm}/argv.json"


def load_t8(arm, root=ROOT_DEFAULT):
    return json.load(open(T8A.argv_path(t8_of(arm), root)))["argv"]


def render(arm, root=ROOT_DEFAULT, t8=None):
    t = list(t8 if t8 is not None else load_t8(arm, root))
    t[t.index("--out") + 1] = out_path(arm, root)
    t[t.index("--dagger-p") + 1] = DOSE
    return t


def verify_one(arm, toks, root=ROOT_DEFAULT, t8=None):
    """problems of one T9 argv vs its T8 pair; [] = pass. EXACTLY --out and --dagger-p differ (token by token, same length, same order); T8's own rule holds on the T8 side."""
    toks = [str(x) for x in toks]
    t8 = [str(x) for x in (t8 if t8 is not None else load_t8(arm, root))]
    if arm not in ARMS:
        return [f"{arm!r} is not a T9 arm"]
    bad = [f"T8 pair: {x}" for x in T8A.verify_one(t8_of(arm), t8, root)]
    if bad:
        return bad
    if len(toks) != len(t8):
        return [f"token count {len(toks)} != T8's {len(t8)} (only the values of --out and --dagger-p may differ)"]
    for i, (x, y) in enumerate(zip(toks, t8)):
        if x != y:
            prev = t8[i - 1] if i else ""
            if prev not in ALLOWED_DIFF:
                bad.append(f"token {i} {x!r} differs from T8's {y!r} (only the values of {list(ALLOWED_DIFF)} may differ)")
    g = lambda t, f: t[t.index(f) + 1] if f in t else None
    if g(toks, "--out") != out_path(arm, root):
        bad.append(f"--out {g(toks, '--out')!r}, expected {out_path(arm, root)!r}")
    if g(toks, "--dagger-p") != DOSE:
        bad.append(f"--dagger-p {g(toks, '--dagger-p')!r}, the card's only dose is {DOSE}")
    if g(t8, "--dagger-p") != T8_DOSE:
        bad.append(f"the T8 pair's --dagger-p {g(t8, '--dagger-p')!r}, expected {T8_DOSE}")
    if g(toks, "--dagger-label") != LABEL:
        bad.append(f"--dagger-label {g(toks, '--dagger-label')!r}, expected {LABEL!r}")
    if toks.count("--dagger-p") != 1 or toks.count("--dagger-label") != 1 or toks.count("--out") != 1:
        bad.append("--dagger-p / --dagger-label / --out must each appear exactly once")
    if "--dagger-label-cache" in toks:
        bad.append("--dagger-label-cache is not part of the T9 argv")
    if g(toks, "--steps") != "3000":
        bad.append(f"--steps {g(toks, '--steps')!r}, expected 3000")
    return bad


def diff_tokens(a, b):
    """the (index, a, b) triples where two same-length argvs differ"""
    return [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]


def cmd_render(a):
    for arm in ARMS:
        t = render(arm, a.root)
        bad = verify_one(arm, t, a.root)
        if bad:
            print(f"REFUSED {arm}: {bad}")
            return 1
        p = os.path.join(a.out_dir, f"argv_{arm}.json") if a.out_dir else argv_path(arm, a.root)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump({"argv": t}, open(p, "w"), indent=1)
        d = diff_tokens(t, load_t8(arm, a.root))
        print("wrote", p, "diff vs T8:", [(i, x, y) for i, x, y in d])
    return 0


def cmd_verify(a):
    n_bad = 0
    for arm in ARMS:
        p = os.path.join(a.out_dir, f"argv_{arm}.json") if a.out_dir else argv_path(arm, a.root)
        if not os.path.isfile(p):
            print(f"MISSING {p}")
            n_bad += 1
            continue
        bad = verify_one(arm, json.load(open(p))["argv"], a.root)
        print(f"{arm}: {'PASS' if not bad else 'FAIL ' + '; '.join(bad)}")
        n_bad += bool(bad)
    print("ZZ T9 ARGV", "PASS" if not n_bad else "FAIL")
    return 1 if n_bad else 0


def cmd_selftest(a=None):
    res = {}
    for arm in ARMS:
        good = render(arm)
        res[f"{arm}:clean"] = verify_one(arm, good) == []
        res[f"{arm}:diff_is_exactly_out_and_dose"] = sorted(x[1] for x in diff_tokens(good, load_t8(arm))) == sorted([out_path(arm), DOSE]) and \
            len(diff_tokens(good, load_t8(arm))) == 2

        def setf(f, v):
            t = list(good); t[t.index(f) + 1] = v; return t
        muts = {
            "t8_argv_under_t9_name": load_t8(arm)[:], "dose_0.1": setf("--dagger-p", "0.1"), "dose_0.3": setf("--dagger-p", "0.3"), "dose_1.0": setf("--dagger-p", "1.0"),
            "label_human": setf("--dagger-label", "human"), "label_recov": setf("--dagger-label", "recov_v1"), "second_flag": setf("--lr", "2e-4"),
            "steps": setf("--steps", "9000"), "seed": setf("--seed", "7"), "extra_flag": list(good) + ["--w-field", "2.0"],
            "cache_added": list(good) + ["--dagger-label-cache", "C:/Users/Admin/deepbank/recov_cache/x.npz"], "dropped_label": good[:-2],
            "out_is_t8": setf("--out", T8A.out_path(t8_of(arm))), "bank": setf("--dagger-bank", f"{ROOT_DEFAULT}/bank/s{seed_of(arm)}"),
            "bank_sha": setf("--dagger-bank-sha256", "ab" * 32), "init": setf("--init-ckpt", "C:/x/ckpt.pt"), "kappa": setf("--dagger-bank-kappa", "0.3"),
            "label_twice": list(good) + ["--dagger-label", LABEL], "dose_twice": list(good) + ["--dagger-p", "0.5"],
        }
        for k, m in muts.items():
            res[f"{arm}:mut_{k}_refused"] = bool(verify_one(arm, m))
        res[f"{arm}:t8_side_tampered_refused"] = bool(verify_one(arm, good, t8=setf_t(load_t8(arm), "--dagger-p", "0.3")))
    ok = all(res.values())
    print(json.dumps(res, indent=1))
    print("ZZ T9 ARGV SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def setf_t(t, f, v):
    t = list(t)
    t[t.index(f) + 1] = v
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "verify", "selftest"])
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args()
    return {"render": cmd_render, "verify": cmd_verify, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
