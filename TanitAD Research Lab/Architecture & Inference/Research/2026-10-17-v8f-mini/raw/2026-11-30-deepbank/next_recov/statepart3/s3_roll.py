"""s3_roll.py -- PREREG_STATEPART3: the 16 CPU rollouts (RH, RL, RK, RA x seeds 0,1 x fresh RR50E1, aged RR50E1P30).
lever 3's l3_roll.py UNCHANGED (render, run_one), driven with C.ARMS = the 8 arm-seeds, the checkpoint of each arm at rollhist/read/ckpts/<ARM>_s<k>/ckpt_last.pt, outputs under statepart3/out/t1.
The argv template is l3_roll.render (the one that produced T7's known-good argv); only the checkpoint, the tag and the out/log paths differ from T7's.  The refusal diff is against RH's BOX-2 ARGV OF RECORD
(lever3/read/rh_dumps/I10RH_<FORM>_s<k>/argv.json) token by token, for every arm (the executor settings are the card's: the four arms differ in the checkpoint only).
usage: python -I s3_roll.py --diff | --dry [ARM AGE] | ARM AGE [--smoke N]"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
L3READ = "F:/TanitAD-scratch/rollhist/lever3/read"
CKPTS = "F:/TanitAD-scratch/rollhist/read/ckpts"
RH_DUMPS = L3READ + "/rh_dumps"
T7_T1 = NR + "/read7/out/t1"
OUT = HERE + "/out"
os.environ["L3_OUT"] = OUT
sys.path.insert(0, L3READ)
import l3_read_common as C  # noqa: E402

KINDS = ("RH", "RL", "RK", "RA")
ARMS = tuple(f"{a}_s{k}" for a in KINDS for k in (0, 1))
C.ARMS = ARMS                                           # l3_roll's argparse choices and render() assert on it
import l3_roll as R  # noqa: E402

R.HERE, R.OUT = HERE, OUT                               # tmp/ of THIS package; INP (the pinned inputs) stays lever 3's, read-only
R.ckpt_of = lambda arm: f"{CKPTS}/{arm}/ckpt_last.pt"
PATHFLAGS_OUT = ("--out-dir", "--dump-ticks", "--readout-log", "--rule-log")


def _base(p):
    return p.replace("\\", "/").split("/")[-1]


def _up(p):
    return _base(p.replace("\\", "/").rsplit("/", 1)[0])


def ref_argv(arm, age):
    k = int(arm.split("_s")[1])
    d = json.load(open(f"{RH_DUMPS}/I10RH_{R.FORM[age]}_s{k}/argv.json", encoding="utf-8"))
    return d["argv"], d["arm"]


def diff(arm, age, argv=None):
    """token-level diff of the argv against RH's box-2 argv of record.  Every difference carries its rule; anything else is a violation.  The device (cuda -> cpu) is the card's CPU rollout, listed."""
    ref, ref_arm = ref_argv(arm, age)
    ours = argv or R.render(arm, age)
    name = R.run_name(arm, age)
    out = R.out_dir(arm, age)
    viol, diffs = [], []
    if len(ours) != len(ref):
        viol.append(f"token count {len(ours)} != {len(ref)}")
    for i, (o, r) in enumerate(zip(ours, ref)):
        if o == r:
            continue
        flag = ours[i - 1] if i > 0 and ours[i - 1].startswith("--") else None
        if i == 0:
            ok, rule = o.endswith("python.exe") and r.endswith("python.exe"), "interpreter path"
        elif i == 1:
            ok, rule = _base(o) == _base(r) and o.startswith(R.INP + "/build/"), "executor script: same file name, dev-box copy (sha pinned by check_form_inputs)"
        elif flag == "--tree":
            ok, rule = o == C.TREE and r.endswith("/tree"), "tree path"
        elif flag == "--ckpt":
            ok, rule = o == R.ckpt_of(arm) and _base(r) == "ckpt_last.pt", "the arm's checkpoint"
        elif flag == "--tag":
            ok, rule = o == f"{name}_m10_causal_heads" and r.endswith("_m10_causal_heads"), "tag"
        elif flag in ("--tracks", "--eval-join", "--eval-grid", "--qmap"):
            ok, rule = _base(o) == _base(r), "same pinned file name, dev-box path"
        elif flag == "--reader":
            ok, rule = _up(o) == _up(r) and _base(o) == _base(r), "same reader folder, dev-box path"
        elif flag == "--eval-cache":
            ok, rule = o == C.EVAL_CACHE and _base(r) == "cache", "eval cache path"
        elif flag in PATHFLAGS_OUT:
            ok = o.startswith(out) and (flag in ("--out-dir", "--dump-ticks") or _base(o).startswith(_base(r).split(ref_arm)[0]))
            rule = "output/log path of this run"
        elif flag == "--device":
            ok, rule = (o, r) == ("cpu", "cuda"), "card: CPU rollout (box-2 argv of record ran cuda)"
        else:
            ok, rule = False, "NOT ALLOWED"
        diffs.append({"pos": i, "flag": flag if i > 1 else ("python" if i == 0 else "wrapper"), "ours": o, "ref": r, "rule": rule, "ok": bool(ok)})
        if not ok:
            viol.append(f"pos {i} flag {flag}: {o} vs {r}")
    # second diff: against the T7 known-good argv of the same seed and form (only the checkpoint, tag and out/log paths may differ)
    k = int(arm.split("_s")[1])
    t7f = f"{T7_T1}/I10T7_{R.FORM[age]}_s{k}/argv.txt"
    t7 = [ln.rstrip("\n") for ln in open(t7f, encoding="utf-8") if ln.strip()]
    t7viol, t7diffs = [], []
    if len(t7) != len(ours):
        t7viol.append(f"token count {len(ours)} != T7 {len(t7)}")
    for i, (o, t) in enumerate(zip(ours, t7)):
        if o == t:
            continue
        flag = ours[i - 1] if i > 0 and ours[i - 1].startswith("--") else None
        okk = flag in ("--ckpt", "--tag") + PATHFLAGS_OUT
        t7diffs.append({"pos": i, "flag": flag, "ours": o, "t7": t, "ok": okk})
        if not okk:
            t7viol.append(f"pos {i} flag {flag}: {o} vs {t}")
    return {"arm": arm, "age": age, "ref_arm_of_record": ref_arm, "n_tokens": len(ours), "diffs_vs_box2_argv_of_record": diffs, "violations": viol,
            "diffs_vs_T7_known_good": t7diffs, "violations_vs_T7": t7viol, "PASS": not viol and not t7viol}


def verify():
    return {f"{a}|{g}": diff(a, g) for a in ARMS for g in R.AGES}


R.diff = diff                                           # run_one refuses on this diff


def main():
    a = sys.argv[1:]
    if a[:1] == ["--diff"]:
        res = verify()
        json.dump({"note": "argv of each of the 16 rollouts vs RH's box-2 argv of record (rh_dumps/*/argv.json, token by token) and vs T7's known-good argv (read7/out/t1/*/argv.txt)", "all_pass": all(v["PASS"] for v in res.values()),
                   "n_runs": len(res), "rollouts": res}, open(HERE + "/ARGV_DIFF.json", "w", encoding="utf-8"), indent=1)
        print("all_pass", all(v["PASS"] for v in res.values()), "n", len(res))
        for k, v in res.items():
            if not v["PASS"]:
                print("FAIL", k, v["violations"][:3], v["violations_vs_T7"][:3])
        return 0 if all(v["PASS"] for v in res.values()) else 1
    if a[:1] == ["--dry"]:
        for ar, ag in ([(a[1], a[2])] if len(a) >= 3 else [(x, y) for x in ARMS for y in R.AGES]):
            print(f"## {ar} {ag}\n" + " ".join(R.render(ar, ag)))
        return 0
    if len(a) >= 2 and a[0] in ARMS and a[1] in R.AGES:
        smoke = int(a[a.index("--smoke") + 1]) if "--smoke" in a else 0
        return R.run_one(a[0], a[1], smoke)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
