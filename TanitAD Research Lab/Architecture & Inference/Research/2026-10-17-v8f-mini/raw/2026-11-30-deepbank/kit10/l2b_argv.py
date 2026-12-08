#!/usr/bin/env python3
"""l2b_argv.py -- the two L2B arm argvs (L2B_s0, L2B_s1) (PREREG_L2_B, "Arms").
L2B_sK = T6_sK's argv of record (<root>/runs/T6_sK/argv.json) with EXACTLY two changes: --out -> <root>/runs/L2B_sK/train, and `--along-head on` APPENDED at the end.
Nothing else moves (same bank, dagger-p 0.1, NO --dagger-label, 3,000 steps, seed, init). A diff check refuses anything else. T6's own argv rule (kit2/db_argv.verify_one, read only) is run on the T6 side first.
usage: l2b_argv.py render [--root C:/Users/Admin/lever3] [--out-dir DIR] | verify [--root ...] [--out-dir DIR] | selftest
render writes <root>/runs/L2B_sK/argv.json (default; creates the run folder) or, with --out-dir, only DIR/argv_L2B_sK.json (a trial render, the run folders untouched)."""
import argparse, json, os, sys

sys.dont_write_bytecode = True
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit2")
import db_argv as DBA  # noqa: E402  (kit2, read only)

ROOT_DEFAULT = DBA.ROOT_DEFAULT
ARMS = ("L2B_s0", "L2B_s1")
FLAG, VAL = "--along-head", "on"
T6_DOSE = "0.1"


def seed_of(arm):
    return arm.split("_s")[1]


def t6_of(arm):
    return f"T6_s{seed_of(arm)}"


def out_path(arm, root=ROOT_DEFAULT):
    return f"{root}/runs/{arm}/train"


def argv_path(arm, root=ROOT_DEFAULT):
    return f"{root}/runs/{arm}/argv.json"


def load_t6(arm, root=ROOT_DEFAULT):
    return json.load(open(DBA.argv_path(t6_of(arm), root)))["argv"]


def render(arm, root=ROOT_DEFAULT, t6=None):
    t = [str(x) for x in (t6 if t6 is not None else load_t6(arm, root))]
    t[t.index("--out") + 1] = out_path(arm, root)
    return t + [FLAG, VAL]


def verify_one(arm, toks, root=ROOT_DEFAULT, t6=None):
    """problems of one L2B argv vs its T6 pair; [] = pass. Token by token: T6's tokens with the --out value replaced, then exactly [--along-head, on]."""
    toks = [str(x) for x in toks]
    t6 = [str(x) for x in (t6 if t6 is not None else load_t6(arm, root))]
    if arm not in ARMS:
        return [f"{arm!r} is not an L2B arm"]
    bad = [f"T6 pair: {x}" for x in DBA.verify_one(t6_of(arm), t6, root)]
    if bad:
        return bad
    if FLAG in t6:
        return ["the T6 pair already carries --along-head"]
    if len(toks) != len(t6) + 2:
        return [f"token count {len(toks)} != T6's {len(t6)} + 2 (only the --out value changes and `--along-head on` is appended)"]
    if toks[-2:] != [FLAG, VAL]:
        bad.append(f"the last two tokens are {toks[-2:]}, expected {[FLAG, VAL]}")
    for i, (x, y) in enumerate(zip(toks[:len(t6)], t6)):
        if x != y and (i == 0 or t6[i - 1] != "--out"):
            bad.append(f"token {i} {x!r} differs from T6's {y!r} (only the --out value may differ)")
    g = lambda t, f: t[t.index(f) + 1] if f in t else None
    if g(toks, "--out") != out_path(arm, root):
        bad.append(f"--out {g(toks, '--out')!r}, expected {out_path(arm, root)!r}")
    if g(t6, "--out") == g(toks, "--out"):
        bad.append("--out is T6's")
    for f in ("--along-head", "--dagger-p", "--out", "--seed", "--steps", "--dagger-bank", "--dagger-bank-sha256"):
        if toks.count(f) != 1:
            bad.append(f"{f} must appear exactly once (reads {toks.count(f)})")
    if g(toks, "--along-head") != VAL:
        bad.append(f"--along-head {g(toks, '--along-head')!r}, expected {VAL!r}")
    if g(toks, "--dagger-p") != T6_DOSE:
        bad.append(f"--dagger-p {g(toks, '--dagger-p')!r}, expected {T6_DOSE}")
    if "--dagger-label" in toks or "--dagger-label-cache" in toks:
        bad.append("the L2B argv carries no --dagger-label / --dagger-label-cache")
    if g(toks, "--steps") != "3000":
        bad.append(f"--steps {g(toks, '--steps')!r}, expected 3000")
    if g(toks, "--seed") != seed_of(arm):
        bad.append(f"--seed {g(toks, '--seed')!r}, expected {seed_of(arm)}")
    return bad


def diff_tokens(a, b):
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
        print("wrote", p, "diff vs T6:", diff_tokens(t, load_t6(arm, a.root)), "appended:", t[len(load_t6(arm, a.root)):])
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
    print("ZZ L2B ARGV", "PASS" if not n_bad else "FAIL")
    return 1 if n_bad else 0


def setf(t, f, v):
    t = list(t)
    t[t.index(f) + 1] = v
    return t


def cmd_selftest(a=None):
    res = {}
    for arm in ARMS:
        good = render(arm)
        t6 = load_t6(arm)
        res[f"{arm}:clean"] = verify_one(arm, good) == []
        res[f"{arm}:diff_is_exactly_out_plus_append"] = [x[1] for x in diff_tokens(good[:len(t6)], t6)] == [out_path(arm)] and good[len(t6):] == [FLAG, VAL]
        muts = {
            "t6_argv_under_l2b_name": t6[:], "head_off": setf(good, FLAG, "off"), "head_value_yes": setf(good, FLAG, "true"), "head_value_empty": good[:-1] + [""],
            "head_missing": good[:-2], "head_first_not_last": [FLAG, VAL] + t6, "head_twice": good + [FLAG, VAL], "head_flag_only": good[:-1],
            "dropped_flag": good[:5] + good[7:], "dropped_last_t6_flag": t6[:-2] + [FLAG, VAL], "extra_flag": good + ["--w-field", "2.0"], "extra_flag_before_head": good[:-2] + ["--w-field", "2.0", FLAG, VAL],
            "duplicated_flag": good[:-2] + ["--lr", "1e-4", FLAG, VAL], "out_is_t6": setf(good, "--out", f"{ROOT_DEFAULT}/runs/{t6_of(arm)}/train"),
            "out_other_arm": setf(good, "--out", out_path("L2B_s1" if arm == "L2B_s0" else "L2B_s0")),
            "dagger_p_0.5": setf(good, "--dagger-p", "0.5"), "dagger_p_0.3": setf(good, "--dagger-p", "0.3"),
            "dagger_label_added": good[:-2] + ["--dagger-label", "speed_v1", FLAG, VAL], "dagger_label_cache_added": good[:-2] + ["--dagger-label-cache", "C:/x.npz", FLAG, VAL],
            "bank": setf(good, "--dagger-bank", f"{DBA.DB_ROOT}/bank/s{1 - int(seed_of(arm))}"), "bank_sha": setf(good, "--dagger-bank-sha256", "ab" * 32),
            "seed": setf(good, "--seed", "7"), "steps": setf(good, "--steps", "9000"), "init": setf(good, "--init-ckpt", "C:/x/ckpt.pt"), "kappa": setf(good, "--dagger-bank-kappa", "0.3"),
        }
        for k, m in muts.items():
            res[f"{arm}:mut_{k}_refused"] = bool(verify_one(arm, m))
        res[f"{arm}:t6_side_tampered_refused"] = bool(verify_one(arm, good, t6=setf(t6, "--dagger-p", "0.3")))
        res[f"{arm}:t6_side_carries_head_refused"] = bool(verify_one(arm, good, t6=t6 + [FLAG, VAL]))
    ok = all(res.values())
    bad = [k for k, v in res.items() if not v]
    print(json.dumps({"n_checks": len(res), "failed": bad}))
    print("ZZ L2B ARGV SELFTEST", "PASS" if ok else "FAIL", len(res), "checks")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "verify", "selftest"])
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args()
    return {"render": cmd_render, "verify": cmd_verify, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
