"""run_trainfit_after.py -- steps 6-7 of run_dose.py (the trainfit secondary and its naming), run AFTER PRIORSPLIT, with a start gate that fits the
step's measured footprint.

Why: run 3 of run_dose.py (2026-12-07) finished the primary read (DOSE-NO-EFFECT, re-run identical except wall_s) and then stopped with
STOP_MEMORY_6X in the trainfit step: six attempts started at >= 8 GiB free commit and were each killed by the 1.0 GiB guard after 5-17 min
(min free 0.60-0.99 GiB), so the step holds about 7 GB or more. The commands, arguments, environment and kill guard below are copied from
run_dose.py:183-196; only the start gate (12.0 GiB instead of 8.0) and the wait for PRIORSPLIT's rc (so the two never share the box's memory) differ.
Records: trainfit_after.json (steps), trainfit_after.rc (written by run_trainfit_after.cmd)."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
sys.dont_write_bytecode = True
sys.path.insert(0, NR + "/read7")
import r7_gate as G  # noqa: E402

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
PS_RC = NR + "/priorsplit/run_priorsplit.rc"
ATTR_RC = NR + "/l2/attr_run.rc"                     # 2026-12-08: also after the L2 attribution chain (PREREG_L2_ATTR), which needs the same memory
START_GIB, KILL_GIB, WAIT_MEM_S, WAIT_PS_S = 11.0, 1.0, 172800, 172800   # 2026-12-08 07:37Z: 12.0 -> 11.0 (run 1 waited at 11.8 GiB free; the step peaks near 7.4 GB, so 11.0 leaves ~3.6 GiB above the kill guard; the gate is a driver setting, not in PREREG_DOSE; run-1 record trainfit_after_run1.json)


def main():
    rec = {"start_utc": G.now(), "start_gib": START_GIB, "kill_gib": KILL_GIB, "steps": []}
    out = HERE + "/trainfit_after.json"

    def dump():
        json.dump(rec, open(out, "w", encoding="utf-8"), indent=1)

    def log(s):
        print(f"{G.now()} {s}", flush=True)

    t0 = time.time()
    log(f"waiting for {PS_RC} and {ATTR_RC}")
    while not (os.path.isfile(PS_RC) and os.path.isfile(ATTR_RC)):
        if time.time() - t0 > WAIT_PS_S:
            rec["status"] = "STOP_WAIT_PRIORSPLIT"
            dump()
            return 3
        time.sleep(60)
    rec["priorsplit_rc"] = open(PS_RC, encoding="utf-8", errors="replace").read().strip()
    rec["attr_rc"] = open(ATTR_RC, encoding="utf-8", errors="replace").read().strip()
    dump()
    env_run = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    tf_dir = HERE + "/trainfit"
    os.makedirs(tf_dir + "/tmp/labcache", exist_ok=True)
    env_tf = dict(env_run, TRAINFIT_LABEL_CACHE=tf_dir + "/tmp/labcache")
    try:
        rtf, retries = G.run_mem([PY, "-I", "-u", HERE + "/trainfit_t9.py", "--out", tf_dir, "--arms", "T6,T9"], HERE + "/trainfit.log", HERE,
                                 START_GIB, KILL_GIB, WAIT_MEM_S, env=env_tf, log=log,
                                 on_retry=lambda e: (rec["steps"].append({"step": "trainfit", "memory_retry": e}), dump()))
    except RuntimeError as e:
        rec["status"] = f"{e} trainfit"
        dump()
        return 4
    rec["steps"].append({"step": "trainfit", "rc": rtf["rc"], "wall_s": rtf["wall_s"], "min_free_gib": rtf["min_free_gib"], "pass": rtf["rc"] == 0})
    dump()
    r7 = G.run_guarded([PY, "-I", HERE + "/dose_trainfit_read.py"], HERE + "/trainfit.log", HERE, 0, KILL_GIB, WAIT_MEM_S, env=env_run, guard=False, log=log)
    nm2 = None
    try:
        nm2 = json.load(open(HERE + "/RESULT_DOSE_TRAINFIT.json", encoding="utf-8")).get("name")
    except Exception:  # noqa: BLE001
        pass
    rec["steps"].append({"step": "trainfit_name", "rc": r7["rc"], "name": nm2, "pass": r7["rc"] == 0})
    rec["status"] = "TRAINFIT_DONE" if rtf["rc"] == 0 and r7["rc"] == 0 else f"STOP_TRAINFIT rc {rtf['rc']}/{r7['rc']}"
    dump()
    return 0 if rec["status"] == "TRAINFIT_DONE" else 1


if __name__ == "__main__":
    sys.exit(main())
