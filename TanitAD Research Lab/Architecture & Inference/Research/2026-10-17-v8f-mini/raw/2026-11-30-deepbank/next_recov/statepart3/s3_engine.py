"""s3_engine.py -- BESIDE ONLY (names nothing): the four metric families of each arm's aged and fresh runs against RH, through lever 3's UNCHANGED read engines
(l3_aged: LONGITUDINAL / LATERAL / TACTICAL cells + STRATEGIC; the frozen headway and q3 readers via subprocess), exactly as read7/r7_read.py + r7_aged.py drive them for T7 - T6,
with KINDS = (RH, RL, RK, RA), pairs RL-RH, RK-RH, RA-RH (A minus B) and the floor = spread of RH over seeds.  Writes BESIDE_FAMILIES.json.  A failure here is recorded and never blocks RESULT_STATEPART3.
usage: python -I s3_engine.py"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.dont_write_bytecode = True
os.environ["L3_OUT"] = HERE + "/out"
L3 = "F:/TanitAD-scratch/rollhist/lever3/read"
sys.path.insert(0, L3)
import l3_read_common as C
import l3_aged as AG
import l3_read as LR
KINDS = ("RH", "RL", "RK", "RA")
AG.KINDS = KINDS
T1 = HERE + "/out/t1"
STG = HERE + "/work/stage"
FZ = HERE + "/work/frozen"
OTHERS = ("RL", "RK", "RA")


def pairs_list():
    return [(f"{age}:{k}_minus_RH", LR.run(k, age), LR.run("RH", age)) for age in ("aged", "fresh") for k in OTHERS]


LR.pairs_list = pairs_list


def frozen_cmds(t1_root, out_dir):
    cmds = []
    for age in ("fresh", "aged"):
        ps = ",".join(f"I10{a}:I10{b}" for n, a, b in pairs_list() if n.startswith(age + ":"))
        sp = f"I10{LR.run('RH', age)}"
        for name, d, script, extra in (("hw", "headway", "headway_read_r2.py", []), ("q3", "q3", "q3_read_r3.py", ["--same-sign"])):
            cmds.append((f"{name}_{age}", [C.PY, "-u", f"{LR.CODE}/{d}/{script}", "read", "--t1-root", t1_root, "--pairs", ps, "--seeds", "0,1", "--spread-arm", sp, "--spread-seeds", "0,1"] + extra
                         + ["--out-dir", f"{out_dir}/{name}_{age}"], f"{LR.CODE}/{d}"))
    return cmds


def main():
    import glob
    out = {"start_utc": time.strftime("%FT%TZ", time.gmtime()), "note": "BESIDE ONLY; names nothing; floor = spread of RH over seeds 0,1"}
    rec = HERE + "/BESIDE_FAMILIES.json"
    def dump():
        json.dump(out, open(rec, "w", encoding="utf-8"), indent=1)
    if "--dry" in sys.argv:
        for n, a, b in pairs_list():
            print(n, a, b)
        for nm, cmd, cwd in frozen_cmds(T1, FZ):
            print(nm, " ".join(cmd))
        return 0
    os.makedirs(STG, exist_ok=True)
    AG.stage(STG, T1, T1, kinds=KINDS)
    st = AG.setup(STG, (0, 1), kinds=KINDS)
    A = {k: AG.lname(k, "aged") for k in KINDS}
    F = {k: AG.lname(k, "fresh") for k in KINDS}
    try:
        pa = {f"aged:{k}_minus_RH": (A[k], A["RH"]) for k in OTHERS}
        g = AG.read_group(st, [A[k] for k in KINDS], pa, A["RH"], print)
        cells = {nm: AG.named_cells(g, nm, A["RH"]) for nm in pa} if g["engine_controls_pass"] else None
        s = AG.strategic(st, [A[k] for k in KINDS], pa, A["RH"], {r: 30 for r in A.values()}, True, print)
        if cells and s.get("ALL_PASS"):
            for nm in cells:
                cells[nm]["families"]["STRATEGIC"] = s["pairs"][nm]["family"]
        pf = {f"fresh:{k}_minus_RH": (F[k], F["RH"]) for k in OTHERS}
        sf = AG.strategic(st, [F[k] for k in KINDS], pf, F["RH"], {F[k]: 0 for k in KINDS}, False, print, grid=False)
        out["aged_engine"] = {"engine_controls_pass": g["engine_controls_pass"], "pairs": cells, "aged_strategic_all_pass": s.get("ALL_PASS"),
                              "fresh_strategic_families": {nm: sf["pairs"][nm]["family"] for nm in pf} if sf.get("ALL_PASS") else None, "fresh_strategic_all_pass": sf.get("ALL_PASS")}
    except Exception as e:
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
        out["frozen_decide"] = dec
    except Exception as e:
        out["frozen_decide"] = {"error": repr(e)}
    out["end_utc"] = time.strftime("%FT%TZ", time.gmtime())
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
