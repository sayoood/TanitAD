"""rh_engine.py -- BESIDE ONLY (names nothing): the four metric families RH - BS, aged and fresh, STRATEGIC in full, through lever 3's UNCHANGED read engines; PORT of next_recov/bsr/bs_engine.py with the arm kind RGH (folder
kind of RH; lever 3 keeps the name RH for another arm) against the control BS, the floor = the spread of T9r over seeds (kept as in bs_engine).  Dumps: RGH under ridgehead/out/t1, BS under bsr/out/t1, T9r under bhd/out/t1 (all read in place
through junctions, never written).  A failure here is recorded in RH_BESIDE_FAMILIES.json and never blocks the read.  Needs the RH rollouts (aged and fresh, both seeds) to be done.
usage: python -I rh_engine.py [--dry]"""
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = (os.environ.get("BS_NR") or os.path.dirname(HERE)).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
sys.dont_write_bytecode = True
os.environ["L3_OUT"] = HERE + "/out_engine"
L3 = "F:/TanitAD-scratch/rollhist/lever3/read"
sys.path.insert(0, L3)
import l3_read_common as C  # noqa: E402
import l3_aged as AG  # noqa: E402
import l3_read as LR  # noqa: E402

KINDS = ("T9r", "BS", "RGH")
AG.KINDS = KINDS
C.ARMS = ("T9r_s0", "T9r_s1", "BS_s0", "BS_s1", "RGH_s0", "RGH_s1")
ROOT = {"T9r": NR + "/bhd/out/t1", "BS": NR + "/bsr/out/t1", "RGH": HERE + "/out/t1"}
STG = HERE + "/work/stage"
FZ = HERE + "/work/frozen"


def pairs_list():
    return [(f"{age}:RH_minus_BS", LR.run("RGH", age), LR.run("BS", age)) for age in ("aged", "fresh")]


LR.pairs_list = pairs_list


def stage(stage_root, seeds=(0, 1)):
    """junctions (no copies): T9r -> bhd/out/t1, BS -> bsr/out/t1 (the reused control), RGH -> ridgehead/out/t1"""
    for age in ("fresh", "aged"):
        for k in seeds:
            for kd in KINDS:
                AG.link_dir(f"{stage_root}/{AG.key(kd, age, k)}", f"{ROOT[kd]}/{AG.key(kd, age, k)}")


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
    out = {"start_utc": time.strftime("%FT%TZ", time.gmtime()), "note": "BESIDE ONLY; names nothing; pair RH - BS; floor = spread of T9r over seeds 0,1"}
    rec = HERE + "/RH_BESIDE_FAMILIES.json"

    def dump():
        json.dump(out, open(rec, "w", encoding="utf-8"), indent=1)

    if "--dry" in sys.argv:
        for n, a, b in pairs_list():
            print(n, a, b)
        for nm, cmd, cwd in frozen_cmds(STG, FZ):
            print(nm, " ".join(cmd))
        return 0
    os.makedirs(STG, exist_ok=True)
    stage(STG)
    st = AG.setup(STG, (0, 1), kinds=KINDS)
    A = {k: AG.lname(k, "aged") for k in KINDS}
    F = {k: AG.lname(k, "fresh") for k in KINDS}
    try:
        pa = {"aged:RH_minus_BS": (A["RGH"], A["BS"])}
        g = AG.read_group(st, [A[k] for k in KINDS], pa, A["T9r"], print)
        cells = {nm: AG.named_cells(g, nm, A["T9r"]) for nm in pa} if g["engine_controls_pass"] else None
        s = AG.strategic(st, [A[k] for k in KINDS], pa, A["T9r"], {r: 30 for r in A.values()}, True, print)
        if cells and s.get("ALL_PASS"):
            for nm in cells:
                cells[nm]["families"]["STRATEGIC"] = s["pairs"][nm]["family"]
        pf = {"fresh:RH_minus_BS": (F["RGH"], F["BS"])}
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
