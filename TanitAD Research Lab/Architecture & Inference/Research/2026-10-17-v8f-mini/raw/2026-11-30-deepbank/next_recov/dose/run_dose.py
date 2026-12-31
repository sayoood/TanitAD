"""run_dose.py -- the PREREG_DOSE read sequence, unattended, memory-gated (read7/r7_gate.py: two readings of free commit >= 12.5 GiB 60 s apart, own-tree kill below 1.0 GiB), CPU only.
  0. WAIT (polls every 60 s, by this script, never by a model; cap 72 h) until BOTH C:/Users/Admin/lever3/runs/T9_s0/ARM_DONE and T9_s1/ARM_DONE (and their train/ckpt_last.pt) exist.  No rollout starts before.
  1. precondition: the argv of the 4 rollouts equals T6's banked argv except checkpoint / tag / out paths (dose_roll.py --diff all_pass).
  2. the 4 rollouts (dose_roll.py ARM AGE), aged first, one at a time, skipping a run whose T1_DONE exists; a killed partial rollout is deleted by literal path (logged to DELETIONS.log) and retried (max 3 kills).
  3. the 2 CPU replays of the aged runs (next_recov/offset_replay.py) -> replay/REC_T9_s<k>.npz; the replay's scratch output folder is deleted after (logged); the record is kept.
  4. dose_engine.py (BESIDE: four families T9 - T6, STRATEGIC in full; a failure is recorded and never blocks the read).
  5. dose_read.py -> RESULT_DOSE.json (rc 2 = a control failed, name BLOCKED), with the fresh guard (every fresh four-family cell where T9 is separated worse than T6).
  6. trainfit_t9.py --arms T6,T9 (the secondary read; ~35 min CPU; run whatever the primary rc) -> trainfit/RESULT_TRAINFIT.json;  7. dose_trainfit_read.py -> RESULT_DOSE_TRAINFIT.json (PREREG_TRAINFIT bars, E(T6) = 12.48 m).
T6's banked dumps (deepbank/read/out/t1) and replay records (next_recov/replay/REC_T6_s*.npz) are the control side; T6 is never re-rolled.
Records: DOSE_SEQ.json (steps), DOSE.done (one line, also on failure), run_dose.rc (written by run_dose.cmd).
usage: python -I run_dose.py [--start-gib 12.5] [--kill-gib 1.0] [--wait-arm-s 259200] [--wait-mem-s 172800] [--poll-s 60] [--runs DIR] [--rec-dir DIR]"""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
sys.dont_write_bytecode = True
sys.path.insert(0, NR + "/read7")
import r7_gate as G  # noqa: E402

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
RUNS = "C:/Users/Admin/lever3/runs"
OUT_T1 = HERE + "/out/t1"
REPLAY = HERE + "/replay"
DELLOG = DB + "/DELETIONS.log"
FORM = {"fresh": "RR50E1", "aged": "RR50E1P30"}
ARMS = ["T9_s0", "T9_s1"]
N_WIN_AGED = 1271


def n_rec(path):
    try:
        import numpy as np
        return len(np.load(path)["ci"])
    except Exception:  # noqa: BLE001
        return 0


def awaited(runs, arms=ARMS):
    return [p for a in arms for p in (f"{runs}/{a}/ARM_DONE", f"{runs}/{a}/train/ckpt_last.pt")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-gib", type=float, default=12.5)
    ap.add_argument("--kill-gib", type=float, default=1.0)
    ap.add_argument("--wait-arm-s", type=int, default=72 * 3600)
    ap.add_argument("--wait-mem-s", type=int, default=172800)
    ap.add_argument("--poll-s", type=float, default=60)
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--rec-dir", default=HERE)
    a = ap.parse_args(argv)
    REC, DONE = a.rec_dir + "/DOSE_SEQ.json", a.rec_dir + "/DOSE.done"
    assert not os.path.exists(DONE), f"{DONE} exists: a previous sequence finished; move it aside first"
    rec = {"start_utc": G.now(), "steps": []}

    def dump():
        json.dump(rec, open(REC, "w"), indent=1)

    def log(s):
        print(f"{G.now()} {s}", flush=True)

    def finish(status):
        rec["status"], rec["end_utc"] = status, G.now()
        dump()
        open(DONE, "w").write(f"{G.now()} {status}\n")
        log(f"ZZ DOSE-SEQ {status} ZZ")
        return 0 if status == "READS_DONE" else 1

    env_run = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env_rep = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1")

    def run(step, cmd, lf, floor, guard=False, mem=False, env=None, cwd=HERE):
        if mem:
            r, retries = G.run_mem(cmd, lf, cwd, floor, a.kill_gib, a.wait_mem_s, env=env, log=log, on_retry=lambda e: (rec["steps"].append({"step": step, "memory_retry": e}), dump()))
            r["memory_retries"] = len(retries)
            return r
        return G.run_guarded(cmd, lf, cwd, floor, a.kill_gib, a.wait_mem_s, env=env, guard=guard, log=log)

    # ---- 0. wait for both arms; nothing below runs before
    t0 = time.time()
    log("waiting for ARM_DONE and the checkpoint of " + ", ".join(ARMS))
    while True:
        miss = [p for p in awaited(a.runs) if not os.path.isfile(p)]
        if not miss:
            break
        if time.time() - t0 > a.wait_arm_s:
            return finish("STOP_WAITED_OUT_ARMS " + ",".join(miss))
        time.sleep(a.poll_s)
    rec["arms_ready_utc"], rec["arm_done"] = G.now(), {x: open(f"{a.runs}/{x}/ARM_DONE", encoding="utf-8", errors="replace").read().strip()[:200] for x in ARMS}
    dump()
    # ---- 1. argv precondition
    r = run("argv_diff", [PY, "-I", HERE + "/dose_roll.py", "--diff"], HERE + "/seq_argv_diff.log", 0, env=env_run)
    ad = json.load(open(HERE + "/ARGV_DIFF.json", encoding="utf-8")) if r["rc"] == 0 and os.path.isfile(HERE + "/ARGV_DIFF.json") else {}
    rec["steps"].append({"step": "argv_diff", "rc": r["rc"], "all_pass": ad.get("all_pass"), "pass": bool(ad.get("all_pass"))})
    dump()
    if not ad.get("all_pass"):
        return finish("STOP_ARGV_DIFF")
    # ---- 2. the rollouts, aged first
    kills = 0
    for age in ("aged", "fresh"):
        for arm in ARMS:
            kind, k = arm.split("_s")
            d = f"{OUT_T1}/I10{kind}_{FORM[age]}_s{k}"
            lf = HERE + f"/roll_{arm}_{age}.log"
            while True:
                if os.path.isfile(d + "/T1_DONE"):
                    rec["steps"].append({"step": f"roll_{arm}_{age}", "skipped": "T1_DONE"})
                    dump()
                    break
                r = run(f"roll_{arm}_{age}", [PY, "-I", HERE + "/dose_roll.py", arm, age], lf, a.start_gib, guard=True, env=env_run)
                t = G.tail(lf, 2500)
                st = {"step": f"roll_{arm}_{age}", "rc": r["rc"], "killed": r["killed"], "wall_s": r["wall_s"], "min_free_gib": r["min_free_gib"], "start_free_gib": r["start_free_gib"], "waited_s": r["waited_s"],
                      "dump_line": ([ln for ln in t.splitlines() if " dump_files " in ln] or [None])[-1]}
                if r["killed"]:
                    kills += 1
                    assert d.startswith(OUT_T1 + "/I10") and os.path.isdir(d), d
                    n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(d) for f in fs)
                    shutil.rmtree(d)
                    open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {d}  {n} B  (own partial rollout killed by the dose memory guard; retried)\n")
                    st["deleted_partial"] = d
                    rec["steps"].append(st)
                    dump()
                    if kills >= 3:
                        return finish(f"STOP_KILLED_3X {arm} {age}")
                    continue
                if r["rc"] != 0 and "memory guard" in t[-600:]:
                    st["refused"] = "memory guard"
                    rec["steps"].append(st)
                    dump()
                    time.sleep(300)
                    continue
                st["pass"] = r["rc"] == 0 and os.path.isfile(d + "/T1_DONE")
                rec["steps"].append(st)
                dump()
                log(f"roll {arm} {age}: rc {r['rc']} T1_DONE {os.path.isfile(d + '/T1_DONE')} wall {r['wall_s']} s")
                if not st["pass"]:
                    return finish(f"STOP_ROLL {arm} {age}")
                break
    # ---- 3. replays of the aged runs
    os.makedirs(REPLAY, exist_ok=True)
    for arm in ARMS:
        kind, k = arm.split("_s")
        recf, outd = f"{REPLAY}/REC_{arm}.npz", f"{REPLAY}/out_{arm}"
        if n_rec(recf) == N_WIN_AGED:
            rec["steps"].append({"step": f"replay_{arm}", "skipped": "record complete"})
            dump()
            continue
        lf = HERE + f"/replay_{arm}.log"
        while n_rec(recf) != N_WIN_AGED:
            try:
                r = run(f"replay_{arm}", [PY, "-I", NR + "/offset_replay.py", f"{OUT_T1}/I10{kind}_{FORM['aged']}_s{k}/argv.txt", outd, recf], lf, a.start_gib, mem=True, env=env_rep, cwd=NR)
            except RuntimeError as e:
                return finish(f"{e} replay_{arm}")
            rec["steps"].append({"step": f"replay_{arm}", "rc": r["rc"], "wall_s": r["wall_s"], "n_windows": n_rec(recf), "pass": r["rc"] == 0 and n_rec(recf) == N_WIN_AGED})
            dump()
            if r["rc"] != 0 or n_rec(recf) != N_WIN_AGED:
                return finish(f"STOP_REPLAY {arm}")
        if os.path.isdir(outd):
            assert outd == f"{HERE}/replay/out_{arm}"
            n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(outd) for f in fs)
            shutil.rmtree(outd)
            open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {outd}  {n} B  (own replay output; the record REC_{arm}.npz is kept; re-creatable by run_dose.py)\n")
    # ---- 4. the four families (beside), 5. the read
    lf = HERE + "/reads.log"
    r = run("engine_beside", [PY, "-I", HERE + "/dose_engine.py"], lf, a.start_gib, guard=True, mem=True, env=dict(env_run))
    rec["steps"].append({"step": "engine_beside", "rc": r["rc"], "wall_s": r["wall_s"], "note": "BESIDE only; a failure is recorded in BESIDE_FAMILIES.json / here and never blocks the primary"})
    dump()
    r = run("read", [PY, "-I", HERE + "/dose_read.py"], lf, a.start_gib, guard=True, mem=True, env=dict(env_run))
    nm = None
    try:
        nm = json.load(open(HERE + "/RESULT_DOSE.json", encoding="utf-8")).get("name")
    except Exception:  # noqa: BLE001
        pass
    rec["steps"].append({"step": "read", "rc": r["rc"], "wall_s": r["wall_s"], "name": nm, "pass": r["rc"] == 0, "note": "rc 2 = a control failed (name BLOCKED)"})
    dump()
    # ---- 6. the secondary read: trainfit_t9.py (T9 in the T8 slot, vs T6), ~35 min CPU; run whatever the primary's rc (it attributes, and a BLOCKED primary still wants it), then 7. name it with PREREG_TRAINFIT's bars
    tf_dir = HERE + "/trainfit"
    os.makedirs(tf_dir + "/tmp/labcache", exist_ok=True)
    env_tf = dict(env_run, TRAINFIT_LABEL_CACHE=tf_dir + "/tmp/labcache")
    rtf = run("trainfit", [PY, "-I", "-u", HERE + "/trainfit_t9.py", "--out", tf_dir, "--arms", "T6,T9"], HERE + "/trainfit.log", a.start_gib, guard=True, mem=True, env=env_tf)
    rec["steps"].append({"step": "trainfit", "rc": rtf["rc"], "wall_s": rtf["wall_s"], "pass": rtf["rc"] == 0})
    dump()
    r7 = run("trainfit_name", [PY, "-I", HERE + "/dose_trainfit_read.py"], HERE + "/trainfit.log", 0, env=env_run)
    nm2 = None
    try:
        nm2 = json.load(open(HERE + "/RESULT_DOSE_TRAINFIT.json", encoding="utf-8")).get("name")
    except Exception:  # noqa: BLE001
        pass
    rec["steps"].append({"step": "trainfit_name", "rc": r7["rc"], "name": nm2, "pass": r7["rc"] == 0})
    dump()
    if r["rc"] != 0:
        return finish(f"STOP_READ rc {r['rc']} name {nm}")
    if rtf["rc"] != 0 or r7["rc"] != 0:
        return finish(f"STOP_TRAINFIT rc {rtf['rc']}/{r7['rc']} name {nm2}")
    return finish("READS_DONE")


if __name__ == "__main__":
    sys.exit(main())
