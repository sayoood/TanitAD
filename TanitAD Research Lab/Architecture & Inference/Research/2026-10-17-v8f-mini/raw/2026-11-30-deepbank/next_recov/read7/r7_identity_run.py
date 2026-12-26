"""r7_identity_run.py -- the two KEY CONTROLS of the recov_v1 read, end to end on the banked T6 dumps (CPU, no rollout):
 IDENTITY: the T7 slot is a renamed copy of T6's banked dumps; the whole read (aged engine read, frozen readers, decide for both ages, names) runs and r7_zero_check requires EVERY difference
           cell of the pair T7 - T6 to read exactly 0 and the name not to be RECOV-HELPS / RECOV-COST / RECOV-HARMS.
 MUTANT  : --mutant: the same, with +1e-9 added to the tracks (cl, ol, fl) of ONE window of the aged s0 and of the fresh s0 T7-slot copies.  r7_zero_check must go RED (--expect red).
Outputs only under read7/identity/ (or read7/identity_mutant/).  Banked inputs (T6 dumps, lever 3's D3K dumps) are read in place; size+mtime of every file under them is snapshotted before and after and
must be equal.  Every step passes r7_gate's two-reading commit gate and retries on a memory stop.  At the end the run's own scratch (the stage copies and the frozen work folder) is removed by literal path
(junctions unlinked first, never followed) and logged in deepbank/DELETIONS.log.
usage: python r7_identity_run.py [--mutant] [--floor-gib 12.5] [--kill-gib 1.0] [--max-wait-s 43200]"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r7_gate as G
import r7_common as D

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
DB = os.path.dirname(os.path.dirname(HERE)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
DELLOG = DB + "/DELETIONS.log"
T6_T1 = DB + "/read/out/t1"
L3_T1 = "F:/TanitAD-scratch/rollhist/lever3/read/out/t1"


def snapshot(roots):
    snap = {}
    for r in roots:
        for d, _, fs in os.walk(r):
            for f in fs:
                p = os.path.join(d, f)
                st = os.stat(p)
                snap[p.replace("\\", "/")] = [st.st_size, st.st_mtime_ns]
    return snap


def remove_stage(stage, allowed_prefix):
    """delete this run's stage by literal path: junction children are unlinked (rmdir, target untouched), real children are removed.  Returns bytes removed (copies only)."""
    stage = stage.replace("\\", "/")
    assert stage.startswith(allowed_prefix) and os.path.isdir(stage), stage
    n = 0
    for name in os.listdir(stage):
        p = f"{stage}/{name}"
        if os.path.isdir(p) and D.is_reparse(p):
            subprocess.run(["cmd", "/c", "rmdir", p.replace("/", "\\")], capture_output=True)
        elif os.path.isdir(p):
            n += sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)
            shutil.rmtree(p)
        else:
            os.remove(p)
    os.rmdir(stage)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", action="store_true")
    ap.add_argument("--floor-gib", type=float, default=12.5)
    ap.add_argument("--kill-gib", type=float, default=1.0)
    ap.add_argument("--max-wait-s", type=int, default=12 * 3600)
    ap.add_argument("--keep-scratch", action="store_true")
    a = ap.parse_args()
    W = HERE + ("/identity_mutant" if a.mutant else "/identity")
    os.makedirs(W, exist_ok=True)
    STG, FZ = W + "/stage", W + "/frozen"
    REC = {"mutant": a.mutant, "start_utc": G.now(), "steps": []}

    def dump():
        json.dump(REC, open(W + "/IDENTITY_RUN.json", "w"), indent=1)

    def step(name, cmd, heavy=True, ok_rc=(0,)):
        lf = W + f"/{name}.log"
        if heavy:
            r, retries = G.run_mem(cmd, lf, HERE, a.floor_gib, a.kill_gib, a.max_wait_s, log=lambda s: print(s, flush=True), on_retry=lambda e: (REC["steps"].append({"step": name, "memory_retry": e}), dump()))
        else:
            r, retries = G.run_guarded(cmd, lf, HERE, 0, a.kill_gib, 0, guard=False, gap_s=0, log=lambda s: print(s, flush=True)), []
        REC["steps"].append({"step": name, **r, "memory_retries": len(retries), "pass": r["rc"] in ok_rc and not r["killed"]})
        dump()
        if r["rc"] not in ok_rc or r["killed"]:
            print(f"STOP {name} rc {r['rc']} killed {r['killed']}", flush=True)
            sys.exit(1)

    roots = [T6_T1, L3_T1]
    before = snapshot(roots)
    json.dump({"n_files": len(before), "files": before}, open(W + "/SNAP_BEFORE.json", "w"))
    step("stage", [PY, "-I", HERE + "/r7_read.py", "stage", "--stage", STG, "--identity"] + (["--mutant-1e9"] if a.mutant else []), heavy=False)
    step("aged", [PY, "-I", HERE + "/r7_read.py", "aged", "--stage", STG, "--out", W + "/RESULT_AGED.json"])
    step("frozen", [PY, "-I", HERE + "/r7_read.py", "frozen", "--t1-root", STG, "--out-dir", FZ, "--run"])
    for age in ("fresh", "aged"):
        q3 = sorted(glob.glob(f"{FZ}/q3_{age}/**/RESULT_Q3*.json", recursive=True))
        hw = sorted(glob.glob(f"{FZ}/hw_{age}/**/RESULT_HEADWAY*.json", recursive=True))
        assert len(q3) == 1 and len(hw) == 1, (age, q3, hw)
        step(f"decide_{age}", [PY, "-I", HERE + "/r7_read.py", "decide", "--q3", q3[0], "--hw", hw[0], "--out", W + f"/RESULT_{age.upper()}_DECIDE.json"], heavy=False)
    step("names", [PY, "-I", HERE + "/r7_names.py", "--aged", W + "/RESULT_AGED.json", "--fresh", W + "/RESULT_FRESH_DECIDE.json", "--aged-frozen", W + "/RESULT_AGED_DECIDE.json", "--out", W + "/NAMES.json"],
         heavy=False)
    step("zero_check", [PY, "-I", HERE + "/r7_zero_check.py", "--aged", W + "/RESULT_AGED.json", "--fresh", W + "/RESULT_FRESH_DECIDE.json", "--aged-decide", W + "/RESULT_AGED_DECIDE.json",
                        "--names", W + "/NAMES.json", "--out", W + "/ZERO_CHECK.json", "--expect", "red" if a.mutant else "green"], heavy=False)
    after = snapshot(roots)
    REC["banked_inputs_unchanged"] = before == after
    REC["n_banked_files"] = len(after)
    if not a.keep_scratch:
        n = remove_stage(STG, DB + "/next_recov/read7/identity")
        assert FZ.startswith(DB + "/next_recov/read7/identity")
        shutil.rmtree(FZ)
        open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {STG}  {n} B  (read7 {'mutant' if a.mutant else 'identity'} control: own stage copies, junctions unlinked)\n"
                                                  f"{G.now()}  {FZ}  (read7 {'mutant' if a.mutant else 'identity'} control: own frozen-reader work folder, results banked in IDENTITY_*/RESULT_*.json)\n")
    REC["end_utc"] = G.now()
    REC["status"] = "DONE" if REC["banked_inputs_unchanged"] else "BANKED_INPUT_CHANGED"
    dump()
    print("IDENTITY RUN", REC["status"], json.dumps([(s["step"], s.get("pass")) for s in REC["steps"] if "pass" in s]), flush=True)
    return 0 if REC["status"] == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main())
