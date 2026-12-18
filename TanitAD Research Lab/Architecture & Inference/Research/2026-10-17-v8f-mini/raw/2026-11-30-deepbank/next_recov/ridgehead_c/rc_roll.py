"""rc_roll.py -- PREREG_RIDGEHEAD_C (H-ST-RH-3): the CPU rollouts of RC (= RW's rollout with the readout's weights zeroed, so the dv_hat of every call is the constant c_K).
A thin wrapper: it IMPORTS ridgehead_w/rw_roll.py (never edited), sets its folder kind to RGC (checked unused in statepart.DUMP_ROOT, lever3, bsr, ridgehead, ridgehead_w) and calls its run() with RC's readout, out root RC/out/t1 and record dir RC/out/replay.
rw_roll.py's child (the process that rolls) is that same unchanged file; it takes the kind only through the argv / out folder names rendered here (I10RGC_...).  Every path is guarded: nothing may point into ridgehead_w/ or ridgehead/.
usage: python -I -X utf8 rc_roll.py --diff | --dry [RC_sK AGE] | RC_sK AGE [--smoke N_CLIPS] [--out-root DIR] [--rec-dir DIR]        (AGE: aged | fresh)"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
for _p in (HERE, NR + "/ridgehead_w"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import rw_roll as RR  # noqa: E402

KIND = "RGC"
RW_KIND = "RGW"
RW_ROLL_SHA = "bfa944b8379e1e9386f90eb719a687b1616537ec7f63006ecfc57a22d911a338"
OUT = HERE + "/out"
OUT_T1, REPLAY = OUT + "/t1", OUT + "/replay"
RW_OUT_T1 = RR.OUT_T1                 # RW's rollouts (read only; the primary's control)
FORBIDDEN = (NR + "/ridgehead_w", NR + "/ridgehead")
RR.KIND = KIND                        # rw_roll.to_rh / run_key / out_dir_of read this module global
RR.HERE = HERE                        # its tmp folder (TMP / TEMP of the child) and its default readout path become RC's


def _norm(p):
    return os.path.realpath(p).replace("\\", "/").rstrip("/").lower()


def guard(path, base=None):
    """a path RC may write: under RC/out (or `base`) and under none of the forbidden folders.  -> the path; raises SystemExit otherwise"""
    base = _norm(base or OUT)
    p = _norm(path)
    if any(p == _norm(f) or p.startswith(_norm(f) + "/") for f in FORBIDDEN):
        raise SystemExit(f"REFUSED: {path} is inside ridgehead_w/ or ridgehead/ (RW's dumps and record must stay byte-identical)")
    if not (p == base or p.startswith(base + "/")):
        raise SystemExit(f"REFUSED: {path} is not under {base}")
    return path


def readout_file(k, out=None):
    return f"{out or OUT}/readout_s{k}.npz"


def run(k, age, smoke=0, out_root=None, rec_dir=None, readout=None, base=None):
    """-> rw_roll.run(...) with RC's readout, kind RGC, RC's folders; the identity mode is not offered; every write target guarded; the code path check (C1) is made before the spawn"""
    out_root, rec_dir = out_root or OUT_T1, rec_dir or REPLAY
    guard(out_root, base), guard(rec_dir, base)
    if age not in ("aged", "fresh"):
        raise SystemExit("REFUSED: RC rolls the aged and the fresh form only")
    if RR.sha256_file(RR.__file__) != RW_ROLL_SHA:
        raise SystemExit("REFUSED: ridgehead_w/rw_roll.py changed (C1): sha256 != " + RW_ROLL_SHA)
    if RR.KIND != KIND:
        raise SystemExit("REFUSED: the folder kind is not RGC")
    readout = readout or readout_file(k)
    return RR.run(k, age, False, smoke, out_root, readout, rec_dir)


def rc_argv(age, k, out_root=None):
    return RR.rw_argv(age, k, out_root=out_root or OUT_T1)


def verify():
    """RC's rendered argv vs BS's argv on disk (allowed: --tag and the four path flags) AND vs RW's argv on disk (same allowance): C5 before any run"""
    res = {}
    for k in (0, 1):
        for age in ("aged", "fresh"):
            a = rc_argv(age, k)
            d, v = RR.diff_tokens(a, RR.bs_argv(age, k))
            rw = RR.read_argv_file(f"{RW_OUT_T1}/{RR.run_key(RW_KIND, age, k)}/argv.txt")
            d2, v2 = RR.diff_tokens(a, rw)
            res[f"RC_s{k}|{age}"] = {"n_tokens": len(a), "vs_BS": {"diffs": d, "violations": v}, "vs_RW": {"diffs": d2, "violations": v2}, "PASS": not v and not v2}
    return res


def main():
    a = sys.argv[1:]
    if a[:1] == ["--diff"]:
        res = verify()
        ok = all(v["PASS"] for v in res.values())
        os.makedirs(OUT, exist_ok=True)
        json.dump({"note": "RC argv (rendered) vs BS's and vs RW's argv.txt on disk; allowed: --tag and the four out / log path flags", "all_pass": ok, "rollouts": res}, open(HERE + "/RC_ARGV_DIFF.json", "w", encoding="utf-8"), indent=1)
        print("all_pass", ok, "n", len(res))
        return 0 if ok else 1
    if a[:1] == ["--dry"]:
        for k, age in ([(int(a[1].split("_s")[1]), a[2])] if len(a) >= 3 else [(k, g) for k in (0, 1) for g in ("aged", "fresh")]):
            print(f"## RC_s{k} {age}\n" + " ".join(rc_argv(age, k)))
        return 0
    if len(a) >= 2 and a[0] in ("RC_s0", "RC_s1") and a[1] in ("aged", "fresh"):
        sm = int(a[a.index("--smoke") + 1]) if "--smoke" in a else 0
        orr = a[a.index("--out-root") + 1] if "--out-root" in a else None
        rd = a[a.index("--rec-dir") + 1] if "--rec-dir" in a else None
        return run(int(a[0][-1]), a[1], sm, orr, rd)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
