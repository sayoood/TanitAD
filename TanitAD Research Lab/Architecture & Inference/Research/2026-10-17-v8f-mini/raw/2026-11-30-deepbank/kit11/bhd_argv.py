#!/usr/bin/env python3
"""bhd_argv.py -- the two B-hd arm argvs (BHD_s0, BHD_s1) (PREREG_L2_BHD, "Arms").
BHD_sK = T9_sK's argv of record (<root>/runs/T9_sK/argv.json) with EXACTLY two changes: --out -> <root>/runs/BHD_sK/train, and `--along-head on` APPENDED at the end.
Nothing else moves (dose 0.5, --dagger-label speed_v1 with NO label cache, T6's deep bank by path and sha256, ticks 1,2,3, 3,000 steps, the seed, the init). A diff check refuses anything else.
T9's own argv rule (kit9/t9_argv.verify_one, read only) is run on the T9 side first.
usage: bhd_argv.py render [--root C:/Users/Admin/lever3] [--out-dir DIR] | verify [--root ...] [--out-dir DIR] | selftest
render writes <root>/runs/BHD_sK/argv.json (default; creates the run folder) or, with --out-dir, only DIR/argv_BHD_sK.json (a trial render, the run folders untouched)."""
import argparse, json, os, sys

sys.dont_write_bytecode = True
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit9")
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit8")
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit2")
import t9_argv as T9A  # noqa: E402  (kit9, read only)
import db_argv as DBA  # noqa: E402  (kit2, read only)

ROOT_DEFAULT = DBA.ROOT_DEFAULT
ARMS = ("BHD_s0", "BHD_s1")
FLAG, VAL = "--along-head", "on"
DOSE = "0.5"
LABEL = "speed_v1"
BANK = {"0": ("C:/Users/Admin/deepbank/bank/s0", "416b873352777ad365ece33ad91fecd9902fb73a5e9f05c61e9e64e2ba3ab082"),      # T6's deep bank (ticks 1,2,3): literal path and sha256 of bank.json
        "1": ("C:/Users/Admin/deepbank/bank/s1", "1b37729304fd046deab79be219a5268bcf70f51ab1b8503cd386dfe7a5cbe302")}


def seed_of(arm):
    return arm.split("_s")[1]


def t9_of(arm):
    return f"T9_s{seed_of(arm)}"


def out_path(arm, root=ROOT_DEFAULT):
    return f"{root}/runs/{arm}/train"


def argv_path(arm, root=ROOT_DEFAULT):
    return f"{root}/runs/{arm}/argv.json"


def load_t9(arm, root=ROOT_DEFAULT):
    return json.load(open(T9A.argv_path(t9_of(arm), root)))["argv"]


def render(arm, root=ROOT_DEFAULT, t9=None):
    t = [str(x) for x in (t9 if t9 is not None else load_t9(arm, root))]
    t[t.index("--out") + 1] = out_path(arm, root)
    return t + [FLAG, VAL]


def verify_one(arm, toks, root=ROOT_DEFAULT, t9=None):
    """problems of one BHD argv vs its T9 pair; [] = pass. Token by token: T9's tokens with the --out value replaced, then exactly [--along-head, on]."""
    toks = [str(x) for x in toks]
    t9 = [str(x) for x in (t9 if t9 is not None else load_t9(arm, root))]
    if arm not in ARMS:
        return [f"{arm!r} is not a BHD arm"]
    bad = [f"T9 pair: {x}" for x in T9A.verify_one(t9_of(arm), t9, root)]
    if bad:
        return bad
    if FLAG in t9:
        return ["the T9 pair already carries --along-head"]
    if len(toks) != len(t9) + 2:
        return [f"token count {len(toks)} != T9's {len(t9)} + 2 (only the --out value changes and `--along-head on` is appended)"]
    if toks[-2:] != [FLAG, VAL]:
        bad.append(f"the last two tokens are {toks[-2:]}, expected {[FLAG, VAL]}")
    for i, (x, y) in enumerate(zip(toks[:len(t9)], t9)):
        if x != y and (i == 0 or t9[i - 1] != "--out"):
            bad.append(f"token {i} {x!r} differs from T9's {y!r} (only the --out value may differ)")
    g = lambda t, f: t[t.index(f) + 1] if f in t else None
    if g(toks, "--out") != out_path(arm, root):
        bad.append(f"--out {g(toks, '--out')!r}, expected {out_path(arm, root)!r}")
    if g(t9, "--out") == g(toks, "--out"):
        bad.append("--out is T9's")
    for f in ("--along-head", "--dagger-p", "--out", "--seed", "--steps", "--dagger-bank", "--dagger-bank-sha256", "--dagger-label"):
        if toks.count(f) != 1:
            bad.append(f"{f} must appear exactly once (reads {toks.count(f)})")
    if g(toks, "--along-head") != VAL:
        bad.append(f"--along-head {g(toks, '--along-head')!r}, expected {VAL!r}")
    if g(toks, "--dagger-p") != DOSE:
        bad.append(f"--dagger-p {g(toks, '--dagger-p')!r}, expected {DOSE}")
    if g(toks, "--dagger-label") != LABEL:
        bad.append(f"--dagger-label {g(toks, '--dagger-label')!r}, expected {LABEL!r}")
    if "--dagger-label-cache" in toks:
        bad.append("the BHD argv carries no --dagger-label-cache (T9's label needs none)")
    if g(toks, "--steps") != "3000":
        bad.append(f"--steps {g(toks, '--steps')!r}, expected 3000")
    if g(toks, "--seed") != seed_of(arm):
        bad.append(f"--seed {g(toks, '--seed')!r}, expected {seed_of(arm)}")
    wb, ws = BANK[seed_of(arm)]
    if (g(toks, "--dagger-bank") or "").replace("\\", "/") != wb:
        bad.append(f"--dagger-bank {g(toks, '--dagger-bank')!r}, expected T6's bank {wb!r}")
    if g(toks, "--dagger-bank-sha256") != ws:
        bad.append(f"--dagger-bank-sha256 {str(g(toks, '--dagger-bank-sha256'))[:12]!r}, expected T6's bank sha256 {ws[:12]!r}")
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
        print("wrote", p, "diff vs T9:", diff_tokens(t, load_t9(arm, a.root)), "appended:", t[len(load_t9(arm, a.root)):])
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
    print("ZZ BHD ARGV", "PASS" if not n_bad else "FAIL")
    return 1 if n_bad else 0


def setf(t, f, v):
    t = list(t)
    t[t.index(f) + 1] = v
    return t


def cmd_selftest(a=None):
    res = {}
    for arm in ARMS:
        good = render(arm)
        t9 = load_t9(arm)
        res[f"{arm}:clean"] = verify_one(arm, good) == []
        res[f"{arm}:diff_is_exactly_out_plus_append"] = [x[1] for x in diff_tokens(good[:len(t9)], t9)] == [out_path(arm)] and good[len(t9):] == [FLAG, VAL]
        res[f"{arm}:t9_label_is_speed_v1_no_cache"] = t9[t9.index("--dagger-label") + 1] == LABEL and "--dagger-label-cache" not in t9
        muts = {
            "t9_argv_under_bhd_name": t9[:], "head_off": setf(good, FLAG, "off"), "head_value_yes": setf(good, FLAG, "true"), "head_value_empty": good[:-1] + [""],
            "head_missing": good[:-2], "head_first_not_last": [FLAG, VAL] + t9, "head_twice": good + [FLAG, VAL], "head_flag_only": good[:-1],
            "dropped_flag": good[:5] + good[7:], "dropped_last_t9_flag": t9[:-2] + [FLAG, VAL], "extra_flag": good + ["--w-field", "2.0"], "extra_flag_before_head": good[:-2] + ["--w-field", "2.0", FLAG, VAL],
            "duplicated_flag": good[:-2] + ["--lr", "1e-4", FLAG, VAL], "out_is_t9": setf(good, "--out", f"{ROOT_DEFAULT}/runs/{t9_of(arm)}/train"),
            "out_other_arm": setf(good, "--out", out_path("BHD_s1" if arm == "BHD_s0" else "BHD_s0")),
            "dagger_p_0.1": setf(good, "--dagger-p", "0.1"), "dagger_p_0.3": setf(good, "--dagger-p", "0.3"), "dagger_p_1.0": setf(good, "--dagger-p", "1.0"),
            "label_missing": good[:good.index("--dagger-label")] + good[good.index("--dagger-label") + 2:], "label_human": setf(good, "--dagger-label", "human"),
            "label_recov": setf(good, "--dagger-label", "recov_v1"), "label_twice": good[:-2] + ["--dagger-label", LABEL, FLAG, VAL],
            "dagger_label_cache_added": good[:-2] + ["--dagger-label-cache", "C:/x.npz", FLAG, VAL],
            "bank": setf(good, "--dagger-bank", f"{DBA.DB_ROOT}/bank/s{1 - int(seed_of(arm))}"), "bank_sha": setf(good, "--dagger-bank-sha256", "ab" * 32),
            "bank_lever3": setf(good, "--dagger-bank", f"{ROOT_DEFAULT}/bank/s{seed_of(arm)}"),
            "seed": setf(good, "--seed", "7"), "steps": setf(good, "--steps", "9000"), "init": setf(good, "--init-ckpt", "C:/x/ckpt.pt"), "kappa": setf(good, "--dagger-bank-kappa", "0.3"),
        }
        for k, m in muts.items():
            res[f"{arm}:mut_{k}_refused"] = bool(verify_one(arm, m))
        res[f"{arm}:t9_side_tampered_refused"] = bool(verify_one(arm, good, t9=setf(t9, "--dagger-p", "0.3")))
        res[f"{arm}:t9_side_label_tampered_refused"] = bool(verify_one(arm, good, t9=setf(t9, "--dagger-label", "human")))
        res[f"{arm}:t9_side_carries_head_refused"] = bool(verify_one(arm, good, t9=t9 + [FLAG, VAL]))
    ok = all(res.values())
    bad = [k for k, v in res.items() if not v]
    print(json.dumps({"n_checks": len(res), "failed": bad}))
    print("ZZ BHD ARGV SELFTEST", "PASS" if ok else "FAIL", len(res), "checks")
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
