"""sd_roll.py -- PREREG_SPEEDDB: the 4 CPU rollouts (T8_s0, T8_s1 x fresh RR50E1, aged RR50E1P30).
lever 3's l3_roll.py UNCHANGED (render, run_one), driven with C.ARMS = the two T8 arms, the checkpoint at C:/Users/Admin/lever3/runs/T8_s<k>/train/ckpt_last.pt, outputs under speeddb/out/t1.
The argv is the one that produced T6's banked dumps (the T7 read used the same form); refusal diff: token by token against T6's banked argv of the same seed and form
(deepbank/read/out/t1/I10T6_<FORM>_s<k>/argv.txt); only the checkpoint, the tag and the out/log paths may differ.  CUDA_VISIBLE_DEVICES=-1 is set by the driver.
usage: python -I sd_roll.py --diff | --dry [ARM AGE] | ARM AGE [--smoke N]"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
L3READ = "F:/TanitAD-scratch/rollhist/lever3/read"
RUNS = "C:/Users/Admin/lever3/runs"
T6_T1 = DB + "/read/out/t1"
OUT = HERE + "/out"
os.environ["L3_OUT"] = OUT
sys.path.insert(0, L3READ)
import l3_read_common as C  # noqa: E402

ARMS = ("T8_s0", "T8_s1")
C.ARMS = ARMS
import l3_roll as R  # noqa: E402

R.HERE, R.OUT = HERE, OUT
R.ckpt_of = lambda arm: f"{RUNS}/{arm}/train/ckpt_last.pt"
PATHFLAGS_OUT = ("--out-dir", "--dump-ticks", "--readout-log", "--rule-log")
OK_FLAGS = ("--ckpt", "--tag") + PATHFLAGS_OUT


def t6_argv(arm, age):
    k = int(arm.split("_s")[1])
    f = f"{T6_T1}/I10T6_{R.FORM[age]}_s{k}/argv.txt"
    return [ln.rstrip("\n") for ln in open(f, encoding="utf-8") if ln.strip()]


def diff_tokens(ours, ref):
    """-> (diffs, violations); only the checkpoint, the tag and the output / log path flags may differ"""
    viol, diffs = [], []
    if len(ours) != len(ref):
        viol.append(f"token count {len(ours)} != {len(ref)}")
    for i, (o, t) in enumerate(zip(ours, ref)):
        if o == t:
            continue
        flag = ours[i - 1] if i > 0 and ours[i - 1].startswith("--") else None
        ok = flag in OK_FLAGS
        diffs.append({"pos": i, "flag": flag, "ours": o, "t6": t, "ok": bool(ok)})
        if not ok:
            viol.append(f"pos {i} flag {flag}: {o} vs {t}")
    return diffs, viol


def diff(arm, age, argv=None):
    ours = argv or R.render(arm, age)
    diffs, viol = diff_tokens(ours, t6_argv(arm, age))
    return {"arm": arm, "age": age, "n_tokens": len(ours), "diffs_vs_T6_banked_argv": diffs, "violations": viol, "PASS": not viol}


def verify():
    return {f"{a}|{g}": diff(a, g) for a in ARMS for g in R.AGES}


R.diff = diff


def main():
    a = sys.argv[1:]
    if a[:1] == ["--diff"]:
        res = verify()
        json.dump({"note": "argv of each of the 4 T8 rollouts vs T6's banked argv.txt (same seed and form), token by token", "all_pass": all(v["PASS"] for v in res.values()), "n_runs": len(res), "rollouts": res},
                  open(HERE + "/ARGV_DIFF.json", "w", encoding="utf-8"), indent=1)
        print("all_pass", all(v["PASS"] for v in res.values()), "n", len(res))
        for k, v in res.items():
            if not v["PASS"]:
                print("FAIL", k, v["violations"][:3])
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
