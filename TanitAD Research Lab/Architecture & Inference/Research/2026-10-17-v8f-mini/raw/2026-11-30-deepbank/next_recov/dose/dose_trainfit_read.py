"""dose_trainfit_read.py -- the SECONDARY named read of PREREG_DOSE (attribution): trainfit_t9.py (= trainfit.py with T9 in the T8 slot) vs T6, tick 3, named with PREREG_TRAINFIT's bars at E(T6) = 12.48 m
(H-ST-TRAINFIT-1's rows):  LABEL-LEARNED (upper CI < 0, D_fit <= -0.25 x E6 = -3.12 m, both seeds < 0) / LABEL-NOT-LEARNED (the whole CI inside +-0.10 x E6 = +-1.248 m) / UNRESOLVED / BLOCKED (a control fails,
or tick-3 kept rows < 500 per seed).  The names are trainfit.verdict()'s, imported from trainfit_t9.py unchanged, called with the literal E6 = 12.48.  Controls beside: the T6 level E(T6, speed_v1) the run recomputed against the
banked H-ST-TRAINFIT-1 value (within 0.05 m; a difference is reported, not hidden), and the copy-diff check that trainfit_t9.py differs from trainfit.py only in the two arm paths.
usage: python -I dose_trainfit_read.py [--result PATH] [--out PATH]        (CPU, reads one JSON; seconds)"""
import difflib
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
sys.path.insert(0, HERE)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import trainfit_t9 as TF  # noqa: E402

E6_CARD = 12.48          # PREREG_DOSE: E(T6) from H-ST-TRAINFIT-1's rows
BANKED = NR + "/trainfit/RESULT_TRAINFIT.json"
ORIG = NR + "/trainfit/trainfit.py"
COPY = HERE + "/trainfit_t9.py"


def copy_diff_problems(orig=ORIG, copy=COPY):
    """the copy differs from trainfit.py only in: the docstring head, and the two arm paths (T8 -> T9) plus the --arms default; any other changed line is a problem"""
    a = open(orig, encoding="utf-8").read().splitlines()
    b = open(copy, encoding="utf-8").read().splitlines()
    ok_pairs = (("T8_s{k}/argv.json", "T9_s{k}/argv.json"), ("T8_s{k}/selfcheck/c5_t8.json", "T9_s{k}/selfcheck/c5_t9.json"), ('"T6,T8"', '"T6,T9"'), ("the T8_sk argv", "the T9_sk argv"))
    bad = []
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if i1 < 8 and j1 < 8:                                  # the module docstring (top lines)
            continue
        old, new = "\n".join(a[i1:i2]), "\n".join(b[j1:j2])
        exp = old
        for x, y in ok_pairs:
            exp = exp.replace(x, y)
        if exp != new:
            bad.append(f"changed beyond the arm paths: {old[:90]!r} -> {new[:90]!r}")
    return bad


def name_secondary(res, banked=None, e6=E6_CARD):
    """-> dict with the name at the card's E6, the thresholds, and the controls. Pure on the parsed JSONs."""
    v = (res or {}).get("verdict")
    if not isinstance(v, dict):
        return {"name": "BLOCKED", "why": "no verdict block in the trainfit result (a control failed or the read did not finish)"}
    ctl_ok = bool(((res.get("controls") or {}).get("all_pass")))
    d, ci, ps, nps = v["D_fit"], v["ci95"], v["per_seed"], v["n_per_seed"]
    name = TF.verdict(d, ci, e6, ps, nps, ctl_ok)
    out = {"name": name, "tick": v.get("tick"), "D_fit": d, "ci95": ci, "per_seed": ps, "n_per_seed": nps, "E_T6_card_m": e6, "E_T6_recomputed_m": v.get("E_T6_speed_v1"),
           "thresholds_m": {"learned_D_le": -0.25 * e6, "notlearned_ci_inside": [-0.10 * e6, 0.10 * e6]}, "controls_all_pass": ctl_ok,
           "name_at_recomputed_E6_(trainfit.py_own_verdict)": v.get("name"), "meaning_committed": MEANING.get(name)}
    if banked is not None:
        b6 = (banked.get("verdict") or {}).get("E_T6_speed_v1")
        out["E_T6_banked_H_ST_TRAINFIT_1_m"] = b6
        out["E_T6_reproduces_banked_within_0.05_m"] = bool(isinstance(b6, (int, float)) and isinstance(out["E_T6_recomputed_m"], (int, float)) and abs(b6 - out["E_T6_recomputed_m"]) < 0.05)
    return out


MEANING = {
    "LABEL-LEARNED": "with DOSE-NO-EFFECT: a transfer limit (the label is learned on bank states and does not change the rollouts); next L2 (target-speed design)",
    "LABEL-NOT-LEARNED": "with DOSE-NO-EFFECT: five times the dose does not teach it, so not a dose limit; next L2",
    "UNRESOLVED": "no attribution from the train-fit read",
    "BLOCKED": "a control failed or too few tick-3 rows: no attribution",
}


def main():
    a = sys.argv[1:]
    arg = lambda n, d: a[a.index(n) + 1] if n in a else d  # noqa: E731
    rp = arg("--result", HERE + "/trainfit/RESULT_TRAINFIT.json").replace("\\", "/")
    op = arg("--out", HERE + "/RESULT_DOSE_TRAINFIT.json").replace("\\", "/")
    res = json.load(open(rp, encoding="utf-8")) if os.path.isfile(rp) else None
    banked = json.load(open(BANKED, encoding="utf-8")) if os.path.isfile(BANKED) else None
    out = name_secondary(res, banked)
    out["copy_diff_problems"] = copy_diff_problems()
    out["arms"] = (res or {}).get("arms")
    if out["copy_diff_problems"]:
        out["name"] = "BLOCKED"
    json.dump(out, open(op, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: out.get(k) for k in ("name", "D_fit", "ci95", "per_seed", "E_T6_recomputed_m", "E_T6_reproduces_banked_within_0.05_m", "copy_diff_problems")}, indent=1))
    return 0 if out["name"] != "BLOCKED" else 2


if __name__ == "__main__":
    sys.exit(main())
