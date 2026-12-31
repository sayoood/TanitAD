#!/usr/bin/env python3
"""bsm_argv.py -- the two BSM arm argvs (BSM_s0, BSM_s1) of PREREG_L2_BSM (B-s + the supervision mask `--along-sup-code own`). HAND-WRITTEN for kit14 (kit13's bs_argv.py rendered B-s from T9; this renders BSM from B-s).
BSM_sK = BS_sK's argv of record (<root>/runs/BS_sK/argv.json, the arm whose weights and data this mask arm must equal) with EXACTLY two changes: `--out` -> <root>/runs/BSM_sK/train, and the two tokens
`--along-sup-code own` APPENDED. Nothing else moves: W 1.0 (`--w-along-sup`), windows swap (`--along-sup-windows`), dose 0.5, speed_v1 with no label cache, T6's deep bank by path and sha256, 3,000 steps, the seed, the init.
Two layers of check, each refusing on its own: (1) the BS base is verified by kit12's own bs_argv.verify_one (read only; T9 -> BS: exactly --out + the six appended tokens, W 1.0, windows swap), and
(2) every BSM token equals the BS token at the same position (only the --out value may differ), the last two tokens are `--along-sup-code own`, and the flag appears exactly once. A BSM argv without `--along-sup-code own`
(= B-s under the BSM name, the lever silently at its default `any`) is refused; so is a BS or BS4 argv under a BSM name (BS4 = W 4.0, one more differing token).
W and K are pinned in the argv itself and by the checker (env BSM_W / BSM_K, set by the chain from the PI go record).
usage: bsm_argv.py render [--root C:/Users/Admin/lever3] [--out-dir DIR] [--w 1.0] [--k swap] | verify [--root ...] [--out-dir DIR] [--w 1.0] [--k swap] | selftest
render writes <root>/runs/BSM_sK/argv.json (default; CREATES the run folder: only the chain's argv_render step does this) or, with --out-dir, only DIR/argv_BSM_sK.json (a trial render, the run folders untouched)."""
import argparse, importlib.util, json, math, os, sys

sys.dont_write_bytecode = True
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit9")
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit8")
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit2")
import t9_argv as T9A  # noqa: E402  (kit9, read only)
import db_argv as DBA  # noqa: E402  (kit2, read only)

KIT12_BS = "F:/TanitAD-scratch/rollhist/deepbank/kit12/bs_argv.py"
_spec = importlib.util.spec_from_file_location("kit12_bs_argv_ro", KIT12_BS)
BS12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BS12)                        # kit12's B-s argv rule (W 1.0 default, ARMS BS_s0 / BS_s1), read only

ROOT_DEFAULT = DBA.ROOT_DEFAULT
ARMS = ("BSM_s0", "BSM_s1")
FLAG_CODE, CODE_VAL = "--along-sup-code", "own"
BASE_FLAGS = ("--along-head", "--w-along-sup", "--along-sup-windows")      # B-s's own appended flags, kept as they are
NEW_FLAGS = (*BASE_FLAGS, FLAG_CODE)
WINDOWS = ("swap", "all")
W_DEFAULT = os.environ.get("BSM_W", "1.0")
K_DEFAULT = os.environ.get("BSM_K", "swap")
APPENDED = [FLAG_CODE, CODE_VAL]
DOSE, LABEL = "0.5", "speed_v1"


def seed_of(arm):
    return arm.split("_s")[1]


def bs_of(arm):
    return f"BS_s{seed_of(arm)}"


def t9_of(arm):
    return f"T9_s{seed_of(arm)}"


def out_path(arm, root=ROOT_DEFAULT):
    return f"{root}/runs/{arm}/train"


def argv_path(arm, root=ROOT_DEFAULT):
    return f"{root}/runs/{arm}/argv.json"


def load_bs(arm, root=ROOT_DEFAULT):
    return json.load(open(f"{root}/runs/{bs_of(arm)}/argv.json"))["argv"]


def appended(w=None, k=None):
    """the two tokens BSM appends to B-s's argv (w and k are accepted for the callers of kit13's signature and are B-s's own, read from the BS base)"""
    return list(APPENDED)


def render(arm, root=ROOT_DEFAULT, bs=None, w=None, k=None):
    t = [str(x) for x in (bs if bs is not None else load_bs(arm, root))]
    t[t.index("--out") + 1] = out_path(arm, root)
    return t + appended()


def _declared(w, k):
    return str(float(W_DEFAULT if w is None else w)), str(K_DEFAULT if k is None else k)


def verify_one(arm, toks, root=ROOT_DEFAULT, bs=None, w=None, k=None):
    """problems of one BSM argv vs its BS pair; [] = pass. Token by token: B-s's tokens with the --out value replaced, then exactly `--along-sup-code own`."""
    toks = [str(x) for x in toks]
    if arm not in ARMS:
        return [f"{arm!r} is not a BSM arm"]
    bs = [str(x) for x in (bs if bs is not None else load_bs(arm, root))]
    wv, kv = _declared(w, k)
    try:
        wf = float(wv)
    except ValueError:
        wf = float("nan")
    if not (math.isfinite(wf) and wf > 0.0):
        return [f"the declared weight {wv!r} is not a finite number > 0"]
    if kv not in WINDOWS:
        return [f"the declared window kind {kv!r} is not one of {WINDOWS}"]
    bad = [f"BS pair: {x}" for x in BS12.verify_one(bs_of(arm), bs, root, w=wv, k=kv)]
    if bad:
        return bad
    if FLAG_CODE in bs:
        return [f"the BS pair already carries {FLAG_CODE}"]
    if len(toks) != len(bs) + 2:
        return [f"token count {len(toks)} != B-s's {len(bs)} + 2 (only the --out value changes and `{' '.join(APPENDED)}` is appended)"]
    if toks[-2:] != APPENDED:
        bad.append(f"the last two tokens are {toks[-2:]}, expected {APPENDED}")
    for i, (x, y) in enumerate(zip(toks[:len(bs)], bs)):
        if x != y and (i == 0 or bs[i - 1] != "--out"):
            bad.append(f"token {i} {x!r} differs from B-s's {y!r} (only the --out value may differ)")
    g = lambda t, f: t[t.index(f) + 1] if f in t else None
    if g(toks, "--out") != out_path(arm, root):
        bad.append(f"--out {g(toks, '--out')!r}, expected {out_path(arm, root)!r}")
    if g(bs, "--out") == g(toks, "--out"):
        bad.append("--out is B-s's")
    for f in (*NEW_FLAGS, "--dagger-p", "--out", "--seed", "--steps", "--dagger-bank", "--dagger-bank-sha256", "--dagger-label"):
        if toks.count(f) != 1:
            bad.append(f"{f} must appear exactly once (reads {toks.count(f)})")
    if g(toks, FLAG_CODE) != CODE_VAL:
        bad.append(f"{FLAG_CODE} {g(toks, FLAG_CODE)!r}, expected {CODE_VAL!r} (absent / any = B-s under this name)")
    if g(toks, "--along-head") != "on":
        bad.append(f"--along-head {g(toks, '--along-head')!r}, expected 'on'")
    if g(toks, "--w-along-sup") != wv:
        bad.append(f"--w-along-sup {g(toks, '--w-along-sup')!r}, expected {wv!r}")
    if g(toks, "--along-sup-windows") != kv:
        bad.append(f"--along-sup-windows {g(toks, '--along-sup-windows')!r}, expected {kv!r}")
    if g(toks, "--dagger-p") != DOSE:
        bad.append(f"--dagger-p {g(toks, '--dagger-p')!r}, expected {DOSE}")
    if g(toks, "--dagger-label") != LABEL:
        bad.append(f"--dagger-label {g(toks, '--dagger-label')!r}, expected {LABEL!r}")
    if "--dagger-label-cache" in toks:
        bad.append("the BSM argv carries no --dagger-label-cache (T9's label needs none)")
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
        bad = verify_one(arm, t, a.root, w=a.w, k=a.k)
        if bad:
            print(f"REFUSED {arm}: {bad}")
            return 1
        p = os.path.join(a.out_dir, f"argv_{arm}.json") if a.out_dir else argv_path(arm, a.root)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump({"argv": t}, open(p, "w"), indent=1)
        b = load_bs(arm, a.root)
        print("wrote", p, "diff vs B-s:", diff_tokens(t, b), "appended:", t[len(b):])
    return 0


def cmd_verify(a):
    n_bad = 0
    for arm in ARMS:
        p = os.path.join(a.out_dir, f"argv_{arm}.json") if a.out_dir else argv_path(arm, a.root)
        if not os.path.isfile(p):
            print(f"MISSING {p}")
            n_bad += 1
            continue
        bad = verify_one(arm, json.load(open(p))["argv"], a.root, w=a.w, k=a.k)
        print(f"{arm}: {'PASS' if not bad else 'FAIL ' + '; '.join(bad)}")
        n_bad += bool(bad)
    print("ZZ BSM ARGV", "PASS" if not n_bad else "FAIL")
    return 1 if n_bad else 0


def setf(t, f, v):
    t = list(t)
    t[t.index(f) + 1] = v
    return t


def cmd_selftest(a=None):
    res = {}
    for arm in ARMS:
        bs = [str(x) for x in load_bs(arm)]
        t9 = [str(x) for x in T9A_load(arm)]
        good = render(arm)
        bs_under = bs[:]
        bs_under[bs_under.index("--out") + 1] = out_path(arm)                 # B-s's argv under the BSM name (the lever silently at its default)
        bs4 = good[:]
        bs4 = setf(bs4, "--w-along-sup", "4.0")                                # BS4's weight under the BSM name
        bhd = t9[:]
        bhd[bhd.index("--out") + 1] = out_path(arm)
        bhd += ["--along-head", "on"] + APPENDED
        res[f"{arm}:clean"] = verify_one(arm, good) == []
        res[f"{arm}:diff_is_exactly_out_plus_two_tokens"] = [x[1] for x in diff_tokens(good[:len(bs)], bs)] == [out_path(arm)] and good[len(bs):] == APPENDED and len(good) == len(bs) + 2
        res[f"{arm}:bs_base_is_w1_swap"] = bs[bs.index("--w-along-sup") + 1] == "1.0" and bs[bs.index("--along-sup-windows") + 1] == "swap" and FLAG_CODE not in bs
        res[f"{arm}:option2_windows_all_renders_clean_only_when_declared"] = verify_one(arm, good, w=None, k="all") != []
        muts = {
            "bs_argv_under_bsm_name": bs_under, "bs_argv_untouched": bs[:], "bs4_weight_under_bsm_name": bs4, "t9_argv_under_bsm_name": t9[:], "bhd_argv_under_bsm_name": bhd,
            "code_missing": good[:-2], "code_flag_only": good[:-1], "code_value_missing_flag_kept_last": good[:-1] + [""], "code_any": setf(good, FLAG_CODE, "any"), "code_empty": setf(good, FLAG_CODE, ""),
            "code_case": setf(good, FLAG_CODE, "Own"), "code_other": setf(good, FLAG_CODE, "label"), "code_twice": good + [FLAG_CODE, CODE_VAL], "code_first_not_last": good[-2:] + good[:-2],
            "code_before_the_b_s_flags": good[:-8] + APPENDED + good[-8:-2], "code_equals_form": good[:-2] + [FLAG_CODE + "=own"],
            "head_off": setf(good, "--along-head", "off"), "head_missing": good[:good.index("--along-head")] + good[good.index("--along-head") + 2:],
            "w_missing": good[:good.index("--w-along-sup")] + good[good.index("--w-along-sup") + 2:], "w_zero": setf(good, "--w-along-sup", "0.0"), "w_negative": setf(good, "--w-along-sup", "-1.0"),
            "w_nan": setf(good, "--w-along-sup", "nan"), "w_other": setf(good, "--w-along-sup", "0.5"), "w_int_spelling": setf(good, "--w-along-sup", "1"), "w_four": setf(good, "--w-along-sup", "4.0"),
            "windows_flipped": setf(good, "--along-sup-windows", "all"), "windows_bad_value": setf(good, "--along-sup-windows", "none"), "windows_missing": good[:good.index("--along-sup-windows")] + good[good.index("--along-sup-windows") + 2:],
            "dropped_flag": good[:5] + good[7:], "extra_flag": good + ["--w-field", "2.0"], "extra_flag_before_code": good[:-2] + ["--w-field", "2.0"] + good[-2:],
            "duplicated_flag": good[:-2] + ["--lr", "1e-4"] + good[-2:], "out_is_bs": setf(good, "--out", f"{ROOT_DEFAULT}/runs/{bs_of(arm)}/train"),
            "out_other_arm": setf(good, "--out", out_path("BSM_s1" if arm == "BSM_s0" else "BSM_s0")), "out_is_bs4": setf(good, "--out", f"{ROOT_DEFAULT}/runs/BS4_s{seed_of(arm)}/train"),
            "out_is_t9": setf(good, "--out", f"{ROOT_DEFAULT}/runs/{t9_of(arm)}/train"),
            "dagger_p_0.1": setf(good, "--dagger-p", "0.1"), "dagger_p_0.3": setf(good, "--dagger-p", "0.3"), "dagger_p_1.0": setf(good, "--dagger-p", "1.0"), "dagger_p_0.0": setf(good, "--dagger-p", "0.0"),
            "label_missing": good[:good.index("--dagger-label")] + good[good.index("--dagger-label") + 2:], "label_human": setf(good, "--dagger-label", "human"), "label_recov": setf(good, "--dagger-label", "recov_v1"),
            "dagger_label_cache_added": good[:-2] + ["--dagger-label-cache", "C:/x.npz"] + good[-2:],
            "bank": setf(good, "--dagger-bank", f"{DBA.DB_ROOT}/bank/s{1 - int(seed_of(arm))}"), "bank_sha": setf(good, "--dagger-bank-sha256", "ab" * 32), "bank_lever3": setf(good, "--dagger-bank", f"{ROOT_DEFAULT}/bank/s{seed_of(arm)}"),
            "seed": setf(good, "--seed", "7"), "steps": setf(good, "--steps", "9000"), "init": setf(good, "--init-ckpt", "C:/x/ckpt.pt"), "kappa": setf(good, "--dagger-bank-kappa", "0.3"),
        }
        for kk, m in muts.items():
            res[f"{arm}:mut_{kk}_refused"] = bool(verify_one(arm, m))
        res[f"{arm}:bs_side_tampered_refused"] = bool(verify_one(arm, good, bs=setf(bs, "--dagger-p", "0.3")))
        res[f"{arm}:bs_side_w_tampered_refused"] = bool(verify_one(arm, good, bs=setf(bs, "--w-along-sup", "4.0")))
        res[f"{arm}:bs_side_label_tampered_refused"] = bool(verify_one(arm, good, bs=setf(bs, "--dagger-label", "human")))
        res[f"{arm}:bs_side_carries_the_code_flag_refused"] = bool(verify_one(arm, good, bs=bs + APPENDED))
        res[f"{arm}:bs_side_is_t9_refused"] = bool(verify_one(arm, good, bs=t9))
    ok = all(res.values())
    bad = [k for k, v in res.items() if not v]
    print(json.dumps({"n_checks": len(res), "failed": bad}))
    print("ZZ BSM ARGV SELFTEST", "PASS" if ok else "FAIL", len(res), "checks")
    return 0 if ok else 1


def T9A_load(arm, root=ROOT_DEFAULT):
    return json.load(open(T9A.argv_path(t9_of(arm), root)))["argv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "verify", "selftest"])
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--w", default=None, help="the weight (default env BSM_W or 1.0)")
    ap.add_argument("--k", default=None, help="the windows kind swap|all (default env BSM_K or swap)")
    a = ap.parse_args()
    return {"render": cmd_render, "verify": cmd_verify, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
