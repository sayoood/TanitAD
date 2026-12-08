"""run_l2b_read.py -- the PREREG_L2_B (+AM1) read sequence, unattended, memory-gated (read7/r7_gate.py: two readings of free commit >= START GiB 60 s apart, own-tree kill below KILL GiB), CPU only.
  0. argv precondition: l2b_roll.py --diff all_pass (the L2B primary argvs vs T6's banked argvs, the blind argvs vs the arm's own primary argv, the C1 argv).
  1. C1: read_tree_l2b with T6_s0's checkpoint, --max-windows 64 (l2b_roll.py --c1), compared to T6_s0's banked aged dump (l2b_read.py --c1-only, recomputed from the dumps).  A failed C1 stops the sequence (BLOCKED).
  2. T6's 4 blind rollouts (camera-frozen, band-off; aged P30; seeds 0, 1): next_recov/offset_replay.py with the blind argv (dump + the own / logged record in one run).  They need no L2B checkpoint.
  3. WAIT (polls every 60 s, by this script; cap 72 h) until BOTH C:/Users/Admin/lever3/runs/L2B_s0/ARM_DONE and L2B_s1/ARM_DONE (and their train/ckpt_last.pt) exist.  No L2B rollout starts before.
  4. argv diff again, 5. the 4 L2B primary rollouts (aged first), 6. the 4 L2B blind rollouts, 7. the 2 CPU replays of the aged L2B runs -> replay/REC_L2B_s<k>.npz, 8. l2b_engine.py (BESIDE), 9. l2b_read.py -> RESULT_L2B.json.
One heavy job at a time.  T6's banked dumps (deepbank/read/out/t1) and replay records (next_recov/replay/REC_T6_s*.npz) are the control side; T6's PRIMARY runs are never re-rolled.
Records: L2B_SEQ.json (steps), L2B.done (one line, also on failure), run_l2b_read.rc (written by run_l2b_read.cmd).  A relaunch skips every step whose T1_DONE / record already exists.
usage: python -I run_l2b_read.py [--start-gib 11.0] [--kill-gib 1.0] [--wait-arm-s 259200] [--wait-mem-s 172800] [--poll-s 60] [--runs DIR] [--rec-dir DIR] [--out-root DIR]"""
import argparse
import glob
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
ARMS = ["L2B_s0", "L2B_s1"]
N_WIN_AGED = 1271
N_EP = 141
BLIND = [(kind, mode, k) for kind in ("T6", "L2B") for mode in ("cam", "off") for k in (0, 1)]


def n_rec(path):
    try:
        import numpy as np
        return len(np.load(path)["ci"])
    except Exception:  # noqa: BLE001
        return 0


def awaited(runs, arms=ARMS):
    return [p for a in arms for p in (f"{runs}/{a}/ARM_DONE", f"{runs}/{a}/train/ckpt_last.pt")]


def blind_dir(kind, mode, k, out_root=OUT_T1):
    return f"{out_root}/I10{kind}{mode}_{FORM['aged']}_s{k}"


def blind_done(kind, mode, k, out_root=OUT_T1):
    d = blind_dir(kind, mode, k, out_root)
    return os.path.isfile(d + "/T1_DONE")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-gib", type=float, default=11.0)
    ap.add_argument("--kill-gib", type=float, default=1.0)
    ap.add_argument("--wait-arm-s", type=int, default=72 * 3600)
    ap.add_argument("--wait-mem-s", type=int, default=172800)
    ap.add_argument("--poll-s", type=float, default=60)
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--rec-dir", default=HERE)
    ap.add_argument("--out-root", default=OUT_T1)
    a = ap.parse_args(argv)
    REC, DONE = a.rec_dir + "/L2B_SEQ.json", a.rec_dir + "/L2B.done"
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
        log(f"ZZ L2B-SEQ {status} ZZ")
        return 0 if status == "READS_DONE" else 1

    env_run = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", TMP=HERE + "/tmp", TEMP=HERE + "/tmp")
    os.makedirs(HERE + "/tmp", exist_ok=True)

    def run(step, cmd, lf, floor, guard=False, mem=False, env=None, cwd=HERE):
        if mem:
            r, retries = G.run_mem(cmd, lf, cwd, floor, a.kill_gib, a.wait_mem_s, env=env, log=log, on_retry=lambda e: (rec["steps"].append({"step": step, "memory_retry": e}), dump()))
            r["memory_retries"] = len(retries)
            return r
        return G.run_guarded(cmd, lf, cwd, floor, a.kill_gib, a.wait_mem_s, env=env, guard=guard, log=log)

    kills = [0]

    def heavy(step, cmd, lf, out_dir, is_done, env, cwd=HERE):
        """one heavy rollout-like job with the kill-and-retry rule of the dose driver: a partial run killed by the memory guard is deleted by literal path (logged) and retried (max 3 kills over the sequence).  -> True / a STOP status string"""
        while True:
            if is_done():
                rec["steps"].append({"step": step, "skipped": "done"})
                dump()
                return True
            r = run(step, cmd, lf, a.start_gib, guard=True, env=env, cwd=cwd)
            t = G.tail(lf, 2500)
            st = {"step": step, "rc": r["rc"], "killed": r["killed"], "wall_s": r["wall_s"], "min_free_gib": r["min_free_gib"], "start_free_gib": r["start_free_gib"], "waited_s": r["waited_s"]}
            if r["killed"]:
                kills[0] += 1
                if out_dir and os.path.isdir(out_dir):
                    assert out_dir.startswith(a.out_root + "/I10") or out_dir.startswith(HERE + "/c1/"), out_dir
                    n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(out_dir) for f in fs)
                    shutil.rmtree(out_dir)
                    open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {out_dir}  {n} B  (own partial run killed by the L2B read memory guard; retried)\n")
                    st["deleted_partial"] = out_dir
                rec["steps"].append(st)
                dump()
                if kills[0] >= 3:
                    return f"STOP_KILLED_3X {step}"
                continue
            if r["rc"] != 0 and "memory guard" in t[-600:]:
                st["refused"] = "memory guard"
                rec["steps"].append(st)
                dump()
                time.sleep(300)
                continue
            st["pass"] = r["rc"] == 0 and is_done()
            rec["steps"].append(st)
            dump()
            log(f"{step}: rc {r['rc']} done {is_done()} wall {r['wall_s']} s")
            return True if st["pass"] else f"STOP_STEP {step} rc {r['rc']}"

    def argv_diff(tag):
        r = run(tag, [PY, "-I", HERE + "/l2b_roll.py", "--diff"], HERE + "/seq_argv_diff.log", 0, env=env_run)
        ad = json.load(open(HERE + "/ARGV_DIFF.json", encoding="utf-8")) if r["rc"] == 0 and os.path.isfile(HERE + "/ARGV_DIFF.json") else {}
        rec["steps"].append({"step": tag, "rc": r["rc"], "all_pass": ad.get("all_pass"), "n_runs": ad.get("n_runs"), "pass": bool(ad.get("all_pass"))})
        dump()
        return bool(ad.get("all_pass"))

    def blind_job(kind, mode, k):
        """one blind rollout (offset_replay.py with the blind argv: dump + record in one run).  Finished only when the process is done AND the dump holds 141 episodes AND the record 1,271 windows; T1_DONE is written after that check."""
        d = blind_dir(kind, mode, k, a.out_root)
        if os.path.isfile(d + "/T1_DONE"):
            rec["steps"].append({"step": f"blind_{kind}{mode}_s{k}", "skipped": "T1_DONE"})
            dump()
            return True
        nm = f"{kind}{mode}"
        recf = f"{REPLAY}/REC_{nm}_s{k}.npz"
        sys.path.insert(0, HERE)
        import l2b_roll as LR
        while True:
            out, rec_path, cmd = LR.write_blind_argv(kind, mode, k)         # refuses (SystemExit) unless the blind argv differs from the arm's primary argv in exactly the one mode flag
            assert rec_path == recf
            r = run(f"blind_{nm}_s{k}", cmd, HERE + f"/blind_{nm}_s{k}.log", a.start_gib, guard=True, env=env_run, cwd=NR)
            t = G.tail(HERE + f"/blind_{nm}_s{k}.log", 2500)
            nd = len(glob.glob(f"{out}/dump_*/ep*.npz"))
            st = {"step": f"blind_{nm}_s{k}", "rc": r["rc"], "killed": r["killed"], "wall_s": r["wall_s"], "min_free_gib": r["min_free_gib"], "start_free_gib": r["start_free_gib"], "waited_s": r["waited_s"], "dump_files": nd, "record_windows": n_rec(recf)}
            if r["killed"]:
                kills[0] += 1
                assert out.startswith(OUT_T1 + "/I10"), out
                n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(out) for f in fs)
                shutil.rmtree(out)
                open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {out}  {n} B  (own partial blind run killed by the L2B read memory guard; retried)\n")
                st["deleted_partial"] = out
                rec["steps"].append(st)
                dump()
                if kills[0] >= 3:
                    return f"STOP_KILLED_3X blind_{nm}_s{k}"
                continue
            if r["rc"] != 0 and "memory guard" in t[-600:]:
                st["refused"] = "memory guard"
                rec["steps"].append(st)
                dump()
                time.sleep(300)
                continue
            st["pass"] = bool(r["rc"] == 0 and nd == N_EP and n_rec(recf) == N_WIN_AGED)
            rec["steps"].append(st)
            dump()
            if not st["pass"]:
                return f"STOP_BLIND {nm} s{k}"
            open(d + "/T1_DONE", "w").write("ok\n")
            return True

    # ---- 0. argv precondition
    if not argv_diff("argv_diff_start"):
        return finish("STOP_ARGV_DIFF")
    # ---- 1. C1 (reported) and C1_full (gating; PREREG_L2_B_AM3 section 3)
    c1f = a.rec_dir + "/C1FULL_L2B.json"
    c1 = None
    if os.path.isfile(c1f):
        try:
            c1 = json.load(open(c1f, encoding="utf-8"))
        except ValueError:
            c1 = None
    if not (isinstance(c1, dict) and c1.get("pass") is True):
        c1dir = HERE + "/c1/I10T6c1_RR50E1P30_s0"
        res = heavy("c1_rollout", [PY, "-I", HERE + "/l2b_roll.py", "--c1"], HERE + "/c1_rollout.log", c1dir, lambda: os.path.isfile(c1dir + "/T1_DONE"), env_run)
        if res is not True:
            return finish(res)
        c1fd = HERE + "/c1diag/T6full"
        res = heavy("c1full_rollout", [PY, "-I", HERE + "/c1full_diag.py"], HERE + "/c1full_rollout.log", None, lambda: os.path.isfile(c1fd + "/T1_DONE"), env_run)
        if res is not True:
            return finish(res)
        r = run("c1_compare", [PY, "-I", HERE + "/l2b_read.py", "--c1-only"], HERE + "/c1_compare.log", 0, env=env_run)
        c1 = json.load(open(c1f, encoding="utf-8")) if os.path.isfile(c1f) else {}
        rec["steps"].append({"step": "c1_compare", "rc": r["rc"], "pass": c1.get("pass"), "n_windows_exactly_equal": c1.get("n_windows_exactly_equal"), "n_candidate_windows": c1.get("n_candidate_windows"),
                             "max_abs_diff": {k: v.get("max_abs_diff") for k, v in (c1.get("arrays") or {}).items()}})
        dump()
        if c1.get("pass") is not True:
            return finish("STOP_C1FULL_FAILED (every name would read BLOCKED; see C1FULL_L2B.json)")
    else:
        rec["steps"].append({"step": "c1", "skipped": "C1FULL_L2B.json already passes"})
        dump()
    # ---- 2. T6's blind rollouts
    for kind, mode, k in BLIND:
        if kind != "T6":
            continue
        res = blind_job(kind, mode, k)
        if res is not True:
            return finish(res)
    # ---- 3. wait for both arms; nothing L2B below runs before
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
    # ---- 4. argv diff, 5. L2B primary rollouts (aged first)
    if not argv_diff("argv_diff_arms_ready"):
        return finish("STOP_ARGV_DIFF")
    for age in ("aged", "fresh"):
        for arm in ARMS:
            kind, k = arm.split("_s")
            d = f"{a.out_root}/I10{kind}_{FORM[age]}_s{k}"
            res = heavy(f"roll_{arm}_{age}", [PY, "-I", HERE + "/l2b_roll.py", arm, age], HERE + f"/roll_{arm}_{age}.log", d, lambda d=d: os.path.isfile(d + "/T1_DONE"), env_run)
            if res is not True:
                return finish(res)
    # ---- 6. L2B blind rollouts
    for kind, mode, k in BLIND:
        if kind != "L2B":
            continue
        res = blind_job(kind, mode, k)
        if res is not True:
            return finish(res)
    # ---- 7. replays of the aged L2B runs
    os.makedirs(REPLAY, exist_ok=True)
    env_rep = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", TMP=HERE + "/tmp", TEMP=HERE + "/tmp")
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
                r = run(f"replay_{arm}", [PY, "-I", NR + "/offset_replay.py", f"{a.out_root}/I10{kind}_{FORM['aged']}_s{k}/argv.txt", outd, recf], lf, a.start_gib, mem=True, env=env_rep, cwd=NR)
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
            open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {outd}  {n} B  (own replay output; the record REC_{arm}.npz is kept; re-creatable by run_l2b_read.py)\n")
    # ---- 8. the four families (beside), 9. the read
    lf = HERE + "/reads.log"
    r = run("engine_beside", [PY, "-I", HERE + "/l2b_engine.py"], lf, a.start_gib, guard=True, mem=True, env=dict(env_run))
    rec["steps"].append({"step": "engine_beside", "rc": r["rc"], "wall_s": r["wall_s"], "note": "BESIDE only; a failure is recorded in BESIDE_FAMILIES.json / here and never blocks the primary"})
    dump()
    r = run("read", [PY, "-I", HERE + "/l2b_read.py"], lf, a.start_gib, guard=True, mem=True, env=dict(env_run))
    nm = None
    try:
        nm = json.load(open(HERE + "/RESULT_L2B.json", encoding="utf-8")).get("name")
    except Exception:  # noqa: BLE001
        pass
    rec["steps"].append({"step": "read", "rc": r["rc"], "wall_s": r["wall_s"], "name": nm, "pass": r["rc"] == 0, "note": "rc 2 = a control failed (name BLOCKED)"})
    dump()
    if r["rc"] != 0:
        return finish(f"STOP_READ rc {r['rc']} name {nm}")
    return finish("READS_DONE")


if __name__ == "__main__":
    sys.exit(main())
