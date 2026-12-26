"""bsm_engine.py -- BESIDE ONLY (names nothing): the four metric families BSM - T9r, aged and fresh, STRATEGIC in full, through lever 3's UNCHANGED read engines (l3_aged cells + STRATEGIC, the frozen
headway and q3 readers via subprocess), in the form of next_recov/statepart3/s3_engine.py and read7/r7_aged.py.  KINDS = (T9r, BSM); pairs BSM-T9r (A minus B); floor = spread of T9r over seeds.
T9r (the REUSED control) dumps stay in next_recov/bhd/out/t1 (read in place through junctions, never written); the BSM dumps are under bsmr/out/t1.  A failure here is recorded in BESIDE_FAMILIES.json and never blocks the read.
The beside pair BSM - BS (PREREG_L2_BSM) is added when BS_BLOCK_CHECK.json says EQUAL (the B-s files are read in place from next_recov/bsr, never written); `--no-bs` leaves it out.
usage: python -I bsm_engine.py [--dry] [--no-bs]"""
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = (os.environ.get("BSM_NR") or os.path.dirname(HERE)).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
sys.dont_write_bytecode = True
os.environ["L3_OUT"] = HERE + "/out"
L3 = "F:/TanitAD-scratch/rollhist/lever3/read"
sys.path.insert(0, L3)
import l3_read_common as C  # noqa: E402
import l3_aged as AG  # noqa: E402
import l3_read as LR  # noqa: E402



def bs_pair_on(path=None):
    """the BSM - BS pair is read only when the B-s rollout files are the frozen ones: BS_BLOCK_CHECK.json (written by the driver from mm_bs/bs_block_manifest.py check) says equal.  A missing / unreadable record = off."""
    try:
        return json.load(open(path or HERE + "/BS_BLOCK_CHECK.json", encoding="utf-8")).get("equal") is True
    except (OSError, ValueError, AttributeError):
        return False


BS_ON = bool(bs_pair_on() and "--no-bs" not in sys.argv)
KINDS = ("T9r", "BSM") + (("BS",) if BS_ON else ())
AG.KINDS = KINDS
C.ARMS = ("T9r_s0", "T9r_s1", "BSM_s0", "BSM_s1") + (("BS_s0", "BS_s1") if BS_ON else ())
ROOT = {"T9r": NR + "/bhd/out/t1", "BSM": HERE + "/out/t1", "BS": NR + "/bsr/out/t1"}
STG = HERE + "/work/stage"
FZ = HERE + "/work/frozen"


def pairs_list():
    out = [(f"{age}:BSM_minus_T9r", LR.run("BSM", age), LR.run("T9r", age)) for age in ("aged", "fresh")]
    if BS_ON:                                                 # the weight's own effect: the same engines, BSM minus the B-s arm; the floor stays T9r's spread over seeds
        out += [(f"{age}:BSM_minus_BS", LR.run("BSM", age), LR.run("BS", age)) for age in ("aged", "fresh")]
    return out


LR.pairs_list = pairs_list


def stage(stage_root, seeds=(0, 1)):
    """junctions (no copies): T9r -> bhd/out/t1 (the reused control), BSM -> bsmr/out/t1"""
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
    out = {"start_utc": time.strftime("%FT%TZ", time.gmtime()), "note": "BESIDE ONLY; names nothing; pairs BSM - T9r" + (" and BSM - BS" if BS_ON else "") + "; floor = spread of T9r over seeds 0,1", "bs_pair_read": BS_ON}
    rec = HERE + "/BESIDE_FAMILIES.json"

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
        pa = {"aged:BSM_minus_T9r": (A["BSM"], A["T9r"])}
        if BS_ON:
            pa["aged:BSM_minus_BS"] = (A["BSM"], A["BS"])
        g = AG.read_group(st, [A[k] for k in KINDS], pa, A["T9r"], print)
        cells = {nm: AG.named_cells(g, nm, A["T9r"]) for nm in pa} if g["engine_controls_pass"] else None
        s = AG.strategic(st, [A[k] for k in KINDS], pa, A["T9r"], {r: 30 for r in A.values()}, True, print)
        if cells and s.get("ALL_PASS"):
            for nm in cells:
                cells[nm]["families"]["STRATEGIC"] = s["pairs"][nm]["family"]
        pf = {"fresh:BSM_minus_T9r": (F["BSM"], F["T9r"])}
        if BS_ON:
            pf["fresh:BSM_minus_BS"] = (F["BSM"], F["BS"])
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
