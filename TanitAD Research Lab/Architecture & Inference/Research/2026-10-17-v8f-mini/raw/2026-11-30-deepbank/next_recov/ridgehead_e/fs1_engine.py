"""fs1_engine.py -- BESIDE ONLY (names nothing), PREREG_RE_FITSEED.md FIT-MOVES branch: re_engine.py's four metric families with RE's seed-0 arm
replaced by the fold-rng-1 replicate (out/fs1/t1) and RE's seed-1 arm reused (out/t1).  Same read engines, pairs, floor and staging as
re_engine.py (junctions, no copies); its own engine out (out/fs1/out_engine), stage (out/fs1/work) and record (out/fs1/FS1_BESIDE_FAMILIES.json),
so RE's banked RE_BESIDE_FAMILIES.json is never written.  usage: python -I fs1_engine.py [--dry]"""
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = (os.environ.get("BS_NR") or os.path.dirname(HERE)).replace("\\", "/")
FS1 = HERE + "/out/fs1"
sys.dont_write_bytecode = True
os.environ["L3_OUT"] = FS1 + "/out_engine"
L3 = "F:/TanitAD-scratch/rollhist/lever3/read"
sys.path.insert(0, L3)
import l3_read_common as C  # noqa: E402
import l3_aged as AG  # noqa: E402
import l3_read as LR  # noqa: E402

KINDS = ("T9r", "BS", "RGW", "RGE")
AG.KINDS = KINDS
C.ARMS = tuple(f"{k}_s{s}" for k in KINDS for s in (0, 1))
ROOT = {"T9r": NR + "/bhd/out/t1", "BS": NR + "/bsr/out/t1", "RGW": NR + "/ridgehead_w/out/t1", "RGE": HERE + "/out/t1"}
ROOT_RGE_BY_SEED = {0: FS1 + "/t1", 1: HERE + "/out/t1"}         # seed 0: the replicate; seed 1: RE's own arm (its lambda did not move)
STG = FS1 + "/work/stage"
FZ = FS1 + "/work/frozen"
REC = FS1 + "/FS1_BESIDE_FAMILIES.json"


def pairs_list():
    return [(f"{age}:{nm}", LR.run("RGE", age), LR.run(c, age)) for age in ("aged", "fresh") for nm, c in (("RE_minus_BS", "BS"), ("RE_minus_RW", "RGW"))]


LR.pairs_list = pairs_list


def root_of(kd, k):
    return ROOT_RGE_BY_SEED[k] if kd == "RGE" else ROOT[kd]


def stage(stage_root, seeds=(0, 1)):
    for age in ("fresh", "aged"):
        for k in seeds:
            for kd in KINDS:
                AG.link_dir(f"{stage_root}/{AG.key(kd, age, k)}", f"{root_of(kd, k)}/{AG.key(kd, age, k)}")


def frozen_cmds(t1_root, out_dir):
    cmds = []
    for age in ("fresh", "aged"):
        ps = ",".join(f"I10{a}:I10{b}" for n, a, b in pairs_list() if n.startswith(age + ":"))
        sp = f"I10{LR.run('T9r', age)}"
        for name, d, script, extra in (("hw", "headway", "headway_read_r2.py", []), ("q3", "q3", "q3_read_r3.py", ["--same-sign"])):
            cmds.append((f"{name}_{age}", [C.PY, "-u", f"{LR.CODE}/{d}/{script}", "read", "--t1-root", t1_root, "--pairs", ps, "--seeds", "0,1", "--spread-arm", sp, "--spread-seeds", "0,1"] + extra
                         + ["--out-dir", f"{out_dir}/{name}_{age}"], f"{LR.CODE}/{d}"))
    return cmds


def main():
    out = {"start_utc": time.strftime("%FT%TZ", time.gmtime()), "note": "BESIDE ONLY; names nothing; pairs RE' - BS, RE' - RW (RE' = seed 0 at fold rng 1 + RE's seed 1); floor = spread of T9r over seeds 0,1",
           "rge_roots": ROOT_RGE_BY_SEED}

    def dump():
        json.dump(out, open(REC, "w", encoding="utf-8"), indent=1)

    if "--dry" in sys.argv:
        for n, a, b in pairs_list():
            print(n, a, b)
        for age in ("aged", "fresh"):
            for k in (0, 1):
                for kd in KINDS:
                    t = f"{root_of(kd, k)}/{AG.key(kd, age, k)}"
                    print(kd, age, k, t, os.path.isdir(t))
        return 0
    os.makedirs(STG, exist_ok=True)
    stage(STG)
    st = AG.setup(STG, (0, 1), kinds=KINDS)
    A = {k: AG.lname(k, "aged") for k in KINDS}
    F = {k: AG.lname(k, "fresh") for k in KINDS}
    try:
        pa = {"aged:RE_minus_BS": (A["RGE"], A["BS"]), "aged:RE_minus_RW": (A["RGE"], A["RGW"])}
        g = AG.read_group(st, [A[k] for k in KINDS], pa, A["T9r"], print)
        cells = {nm: AG.named_cells(g, nm, A["T9r"]) for nm in pa} if g["engine_controls_pass"] else None
        s = AG.strategic(st, [A[k] for k in KINDS], pa, A["T9r"], {r: 30 for r in A.values()}, True, print)
        if cells and s.get("ALL_PASS"):
            for nm in cells:
                cells[nm]["families"]["STRATEGIC"] = s["pairs"][nm]["family"]
        pf = {"fresh:RE_minus_BS": (F["RGE"], F["BS"]), "fresh:RE_minus_RW": (F["RGE"], F["RGW"])}
        sf = AG.strategic(st, [F[k] for k in KINDS], pf, F["T9r"], {F[k]: 0 for k in KINDS}, False, print, grid=False)
        out["aged_engine"] = {"engine_controls_pass": g["engine_controls_pass"], "pairs": AG.conv(cells) if cells else None, "aged_strategic_all_pass": s.get("ALL_PASS"),
                              "fresh_strategic_families": AG.conv({nm: sf["pairs"][nm]["family"] for nm in pf}) if sf.get("ALL_PASS") else None, "fresh_strategic_all_pass": sf.get("ALL_PASS"),
                              "fresh_strategic_cells": AG.conv({nm: sf["pairs"][nm].get("cells") for nm in pf}) if sf.get("ALL_PASS") else None}
    except Exception as e:  # noqa: BLE001
        out["aged_engine"] = {"error": repr(e)}
    dump()
    try:
        os.makedirs(FZ, exist_ok=True)
        status = {}
        for name, cmd, cwd in frozen_cmds(STG, FZ):
            rc = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL).returncode
            ok, why = LR.q1_only_on_aged_grid(name, rc, f"{FZ}/{name}")
            status[name] = {"rc": rc, "accepted": ok, "why": why}
        out["frozen_status"] = status
        dec = {}
        for age in ("fresh", "aged"):
            q3 = json.load(open(sorted(glob.glob(f"{FZ}/q3_{age}/**/RESULT_Q3*.json", recursive=True))[0], encoding="utf-8"))
            hw = json.load(open(sorted(glob.glob(f"{FZ}/hw_{age}/**/RESULT_HEADWAY*.json", recursive=True))[0], encoding="utf-8"))
            for n, a, b in pairs_list():
                if n.startswith(age + ":"):
                    dec[n] = LR.decide(q3, hw, a, b)
        out["frozen_decide"] = AG.conv(dec)
    except Exception as e:  # noqa: BLE001
        out["frozen_decide"] = {"error": repr(e)}
    out["end_utc"] = time.strftime("%FT%TZ", time.gmtime())
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
