"""run_statepart3.py -- the PREREG_STATEPART3 sequence, unattended, memory-gated (read7/r7_gate.py: 12.5 GiB start floor, own-tree kill below 1.0 GiB), CPU only.
  1. preconditions: ARGV_DIFF.json all_pass, C2_BUILD.json all_pass.
  2. the 16 rollouts (s3_roll.py ARM AGE), one at a time, aged first, skipping a run whose T1_DONE exists; a killed partial rollout is deleted by literal path (logged) and retried (max 3 kills).
  3. the 8 CPU replays of the aged runs (next_recov/offset_replay.py) -> replay/REC_<ARM>_s<k>.npz.
  4. s3_engine.py (BESIDE four families; its failure is recorded, never blocks).
  5. statepart3_read.py -> RESULT_STATEPART3.json.
Writes STATEPART3_SEQ.json as it goes and STATEPART3.done (one line) at the end, also on failure.   usage: python -I run_statepart3.py [--start-gib 12.5] [--kill-gib 1.0] [--wait-mem-s N]"""
import argparse, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
sys.dont_write_bytecode = True
sys.path.insert(0, NR + "/read7")
import r7_gate as G
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
OUT_T1 = HERE + "/out/t1"
REPLAY = HERE + "/replay"
DELLOG = DB + "/DELETIONS.log"
FORM = {"fresh": "RR50E1", "aged": "RR50E1P30"}
KINDS = ("RH", "RL", "RK", "RA")
ARMS = [f"{a}_s{k}" for a in KINDS for k in (0, 1)]
N_WIN_AGED = 1271


def n_rec(path):
    try:
        import numpy as np
        return len(np.load(path)["ci"])
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-gib", type=float, default=12.5)
    ap.add_argument("--kill-gib", type=float, default=1.0)
    ap.add_argument("--wait-mem-s", type=int, default=172800)
    a = ap.parse_args()
    REC, DONE = HERE + "/STATEPART3_SEQ.json", HERE + "/STATEPART3.done"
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
        log(f"ZZ STATEPART3-SEQ {status} ZZ")
        sys.exit(0 if status == "READS_DONE" else 1)

    env_run = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env_rep = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1")

    def run(step, cmd, lf, floor, guard=False, mem=False, env=None, cwd=HERE):
        if mem:
            r, retries = G.run_mem(cmd, lf, cwd, floor, a.kill_gib, a.wait_mem_s, env=env, log=log, on_retry=lambda e: (rec["steps"].append({"step": step, "memory_retry": e}), dump()))
            r["memory_retries"] = len(retries)
            return r
        return G.run_guarded(cmd, lf, cwd, floor, a.kill_gib, a.wait_mem_s, env=env, guard=guard, log=log)

    try:
        ad = json.load(open(HERE + "/ARGV_DIFF.json", encoding="utf-8"))
        c2 = json.load(open(HERE + "/C2_BUILD.json", encoding="utf-8"))
    except OSError as e:
        finish(f"STOP_PRECONDITION_MISSING {e}")
    rec["steps"].append({"step": "preconditions", "argv_diff_all_pass": ad["all_pass"], "c2_all_pass": c2["all_pass"]})
    dump()
    if not (ad["all_pass"] and c2["all_pass"]):
        finish("STOP_PRECONDITION argv diff or C2 build not all-pass")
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
                r = run(f"roll_{arm}_{age}", [PY, "-I", HERE + "/s3_roll.py", arm, age], lf, a.start_gib, guard=True, env=env_run)
                t = G.tail(lf, 2500)
                st = {"step": f"roll_{arm}_{age}", "rc": r["rc"], "killed": r["killed"], "wall_s": r["wall_s"], "min_free_gib": r["min_free_gib"], "start_free_gib": r["start_free_gib"], "waited_s": r["waited_s"],
                      "dump_line": ([ln for ln in t.splitlines() if " dump_files " in ln] or [None])[-1]}
                if r["killed"]:
                    kills += 1
                    assert d.startswith(OUT_T1 + "/I10") and os.path.isdir(d), d
                    n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(d) for f in fs)
                    shutil.rmtree(d)
                    open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {d}  {n} B  (own partial rollout killed by the statepart3 memory guard; retried)\n")
                    st["deleted_partial"] = d
                    rec["steps"].append(st)
                    dump()
                    if kills >= 3:
                        finish(f"STOP_KILLED_3X {arm} {age}")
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
                    finish(f"STOP_ROLL {arm} {age}")
                break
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
                finish(f"{e} replay_{arm}")
            rec["steps"].append({"step": f"replay_{arm}", "rc": r["rc"], "wall_s": r["wall_s"], "n_windows": n_rec(recf), "pass": r["rc"] == 0 and n_rec(recf) == N_WIN_AGED})
            dump()
            if r["rc"] != 0 or n_rec(recf) != N_WIN_AGED:
                finish(f"STOP_REPLAY {arm}")
        if os.path.isdir(outd):
            assert outd == f"{HERE}/replay/out_{arm}"
            n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(outd) for f in fs)
            shutil.rmtree(outd)
            open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {outd}  {n} B  (own replay output; the record REC_{arm}.npz is kept; re-creatable by run_statepart3.py)\n")
    lf = HERE + "/reads.log"
    r = run("engine_beside", [PY, "-I", HERE + "/s3_engine.py"], lf, a.start_gib, guard=True, mem=True, env=dict(env_run))
    rec["steps"].append({"step": "engine_beside", "rc": r["rc"], "wall_s": r["wall_s"], "note": "BESIDE only; a failure is recorded in BESIDE_FAMILIES.json / here and never blocks the primary"})
    dump()
    r = run("read", [PY, "-I", HERE + "/statepart3_read.py"], lf, a.start_gib, guard=True, mem=True, env=dict(env_run))
    nm = None
    try:
        nm = json.load(open(HERE + "/RESULT_STATEPART3.json", encoding="utf-8")).get("name")
    except Exception:
        pass
    rec["steps"].append({"step": "read", "rc": r["rc"], "wall_s": r["wall_s"], "name": nm, "pass": r["rc"] == 0, "note": "rc 2 = a control failed (name BLOCKED)"})
    dump()
    if r["rc"] == 0:
        finish("READS_DONE")
    finish(f"STOP_READ rc {r['rc']} name {nm}")


if __name__ == "__main__":
    main()
