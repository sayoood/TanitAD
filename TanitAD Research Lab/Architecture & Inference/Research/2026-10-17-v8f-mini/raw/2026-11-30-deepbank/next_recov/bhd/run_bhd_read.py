"""run_bhd_read.py -- the PREREG_L2_BHD read sequence, unattended, memory-gated (read7/r7_gate.py: two readings of free commit >= START GiB 60 s apart, own-tree kill below KILL GiB), CPU only.  Port of run_l2b_read.py.
  0. P0: the prereg's sha256 equals PREREG_L2_BHD.sha256 and the frozen value (else STOP_P0).   1. argv precondition: bhd_roll.py --diff all_pass.
  2. NO BHD DATA NEEDED: the 4 T9r rollouts (T9_sK's checkpoint through read_tree_l2b: aged first), the 2 CPU replays of the aged T9r runs -> replay/REC_T9r_sK.npz, C1 (bhd_read.py --c1-only: D_T9r against T6's banked dumps
     reproduces the dose read's per-seed D_T9 within 0.05 m; a failed C1 stops the sequence, every name would read BLOCKED).
  3. WAIT (polls every 60 s, by this script; cap 72 h) until C:/Users/Admin/lever3/runs/BHD_s0/ARM_DONE, BHD_s1/ARM_DONE (and their train/ckpt_last.pt) exist AND C:/Users/Admin/deepbank/bhd_chain.rc reads `RC 0`.  A chain rc that
     reads anything else stops the sequence at once.  No BHD step starts before.
  4. argv diff again, 5. the 4 BHD rollouts (aged first), 6. the 2 replays of the aged BHD runs -> replay/REC_BHD_sK.npz, 7. dvhat_replay.py on each BHD aged argv (--max-windows 20) -> diag/DVHAT_BHD_sK.json (the replay output folder is
     own temp, deleted after, logged), 8. bhd_engine.py (BESIDE), 9. bhd_read.py -> RESULT_BHD.json, 10. only when the name is HD-LOWERS: the 8 blind rollouts (BHD and T9r x cam / off x seeds), then bhd_read.py again.
One heavy job at a time.  F: must have >= 3 GiB free before each rollout (else STOP_F_DISK_LOW, a named marker).  Records: BHD_SEQ.json (steps; a relaunch APPENDS and never overwrites the history), BHD.done (one line, also on failure; a relaunch
moves a failed one aside to BHD.done.<utc>), run_bhd_read.rc (written by run_bhd_read.cmd).  A relaunch skips every step whose T1_DONE / record already exists.
usage: python -I run_bhd_read.py [--start-gib 11.0] [--kill-gib 1.0] [--wait-arm-s 259200] [--wait-mem-s 172800] [--poll-s 60] [--runs DIR] [--rec-dir DIR] [--out-root DIR] [--chain-rc FILE]"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = (os.environ.get("BHD_NR") or os.path.dirname(HERE)).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
sys.dont_write_bytecode = True
sys.path.insert(0, NR + "/read7")
import r7_gate as G  # noqa: E402

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
RUNS = "C:/Users/Admin/lever3/runs"
CHAIN_RC = "C:/Users/Admin/deepbank/bhd_chain.rc"
OUT_T1 = HERE + "/out/t1"
REPLAY = HERE + "/replay"
DIAG = HERE + "/diag"
DELLOG = DB + "/DELETIONS.log"
PREREG_FILE = NR + "/l2/PREREG_L2_BHD.md"
PREREG_SHA_FILE = NR + "/l2/PREREG_L2_BHD.sha256"
PREREG_SHA = "7705a553ccf226bb1b273130c879056fc5a4ebb19ee38c48f82e16093364114d"
FORM = {"fresh": "RR50E1", "aged": "RR50E1P30"}
ARMS = ["BHD_s0", "BHD_s1"]
CTL_ARMS = ["T9r_s0", "T9r_s1"]
N_WIN_AGED = 1271
N_EP = 141
F_FLOOR_GIB = 3.0
BLIND = [(kind, mode, k) for kind in ("BHD", "T9r") for mode in ("cam", "off") for k in (0, 1)]


def n_rec(path):
    try:
        import numpy as np
        return len(np.load(path)["ci"])
    except Exception:  # noqa: BLE001
        return 0


def p0(prereg=None, sha_file=None, want=None):
    """P0: the prereg file's sha256 equals the frozen value and the first token of PREREG_L2_BHD.sha256"""
    prereg, sha_file, want = prereg or PREREG_FILE, sha_file or PREREG_SHA_FILE, want or PREREG_SHA
    try:
        h = hashlib.sha256(open(prereg, "rb").read()).hexdigest()
        filed = open(sha_file, encoding="utf-8").read().split()[0].lower()
    except (OSError, IndexError):
        return False, None, None
    return bool(h == want and filed == want), h, filed


def awaited(runs, arms=ARMS):
    return [p for a in arms for p in (f"{runs}/{a}/ARM_DONE", f"{runs}/{a}/train/ckpt_last.pt")]


def chain_state(path):
    """-> 'ok' (reads RC 0) / 'missing' / 'bad: <text>' (anything else)"""
    if not os.path.isfile(path):
        return "missing"
    t = open(path, encoding="utf-8", errors="replace").read().strip()
    return "ok" if re.fullmatch(r"RC\s+0", t) else f"bad: {t[:80]!r}"


def blind_dir(kind, mode, k, out_root=OUT_T1):
    return f"{out_root}/I10{kind}{mode}_{FORM['aged']}_s{k}"


def f_free_gib(path=HERE):
    return shutil.disk_usage(path).free / 2**30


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
    ap.add_argument("--replay-dir", default=REPLAY)
    ap.add_argument("--chain-rc", default=CHAIN_RC)
    a = ap.parse_args(argv)
    REC, DONE = a.rec_dir + "/BHD_SEQ.json", a.rec_dir + "/BHD.done"
    if os.path.exists(DONE):
        if "READS_DONE" in open(DONE, encoding="utf-8", errors="replace").read():
            raise AssertionError(f"{DONE} says READS_DONE: a finished sequence is never relaunched; move it aside first")
        os.replace(DONE, DONE + "." + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{time.time_ns() % 10**6}")        # a failed earlier sequence: kept aside, history preserved
    rec = {"launches": [], "steps": []}
    if os.path.isfile(REC):
        try:
            rec = json.load(open(REC, encoding="utf-8"))
        except ValueError:
            os.replace(REC, REC + "." + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + ".unreadable")
    rec.setdefault("launches", []).append({"start_utc": G.now()})
    rec.setdefault("steps", [])

    def dump():
        json.dump(rec, open(REC + ".tmp", "w"), indent=1)
        os.replace(REC + ".tmp", REC)

    def log(s):
        print(f"{G.now()} {s}", flush=True)

    def finish(status):
        rec["status"], rec["end_utc"] = status, G.now()
        rec["launches"][-1]["end_utc"], rec["launches"][-1]["status"] = G.now(), status
        dump()
        open(DONE, "w").write(f"{G.now()} {status}\n")
        log(f"ZZ BHD-SEQ {status} ZZ")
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

    def f_low():
        g = f_free_gib(a.rec_dir)
        return f"STOP_F_DISK_LOW {g:.2f} GiB free on F: (< {F_FLOOR_GIB})" if g < F_FLOOR_GIB else None

    def heavy(step, cmd, lf, out_dir, is_done, env, cwd=HERE):
        """one heavy rollout-like job with the kill-and-retry rule of the dose driver: a partial run killed by the memory guard is deleted by literal path (logged) and retried (max 3 kills over the sequence).  -> True / a STOP status string"""
        while True:
            if is_done():
                rec["steps"].append({"step": step, "skipped": "done"})
                dump()
                return True
            low = f_low()
            if low:
                return low
            r = run(step, cmd, lf, a.start_gib, guard=True, env=env, cwd=cwd)
            t = G.tail(lf, 2500)
            st = {"step": step, "rc": r["rc"], "killed": r["killed"], "wall_s": r["wall_s"], "min_free_gib": r["min_free_gib"], "start_free_gib": r["start_free_gib"], "waited_s": r["waited_s"]}
            if r["killed"]:
                kills[0] += 1
                if out_dir and os.path.isdir(out_dir):
                    assert out_dir.startswith(a.out_root + "/I10"), out_dir
                    n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(out_dir) for f in fs)
                    shutil.rmtree(out_dir)
                    open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {out_dir}  {n} B  (own partial run killed by the B-hd read memory guard; retried)\n")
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
            if r["rc"] != 0 and "STOP_F_DISK_LOW" in t[-800:]:
                st["refused"] = "F: disk low"
                rec["steps"].append(st)
                dump()
                return "STOP_F_DISK_LOW (the rollout refused)"
            st["pass"] = r["rc"] == 0 and is_done()
            rec["steps"].append(st)
            dump()
            log(f"{step}: rc {r['rc']} done {is_done()} wall {r['wall_s']} s")
            return True if st["pass"] else f"STOP_STEP {step} rc {r['rc']}"

    def argv_diff(tag):
        r = run(tag, [PY, "-I", HERE + "/bhd_roll.py", "--diff"], HERE + "/seq_argv_diff.log", 0, env=env_run)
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
        recf = f"{a.replay_dir}/REC_{nm}_s{k}.npz"
        sys.path.insert(0, HERE)
        import bhd_roll as LR
        while True:
            low = f_low()
            if low:
                return low
            out, rec_path, cmd = LR.write_blind_argv(kind, mode, k)         # refuses (SystemExit) unless the blind argv differs from the arm's primary argv in exactly the one mode flag
            assert rec_path == recf
            r = run(f"blind_{nm}_s{k}", cmd, HERE + f"/blind_{nm}_s{k}.log", a.start_gib, guard=True, env=env_run, cwd=NR)
            t = G.tail(HERE + f"/blind_{nm}_s{k}.log", 2500)
            nd = len(glob.glob(f"{out}/dump_*/ep*.npz"))
            st = {"step": f"blind_{nm}_s{k}", "rc": r["rc"], "killed": r["killed"], "wall_s": r["wall_s"], "min_free_gib": r["min_free_gib"], "start_free_gib": r["start_free_gib"], "waited_s": r["waited_s"], "dump_files": nd, "record_windows": n_rec(recf)}
            if r["killed"]:
                kills[0] += 1
                assert out.startswith(a.out_root + "/I10"), out
                n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(out) for f in fs)
                shutil.rmtree(out)
                open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {out}  {n} B  (own partial blind run killed by the B-hd read memory guard; retried)\n")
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

    def rolls(arms):
        for age in ("aged", "fresh"):
            for arm in arms:
                kind, k = arm.split("_s")
                d = f"{a.out_root}/I10{kind}_{FORM[age]}_s{k}"
                res = heavy(f"roll_{arm}_{age}", [PY, "-I", HERE + "/bhd_roll.py", arm, age], HERE + f"/roll_{arm}_{age}.log", d, lambda d=d: os.path.isfile(d + "/T1_DONE"), env_run)
                if res is not True:
                    return res
        return True

    def replays(arms):
        os.makedirs(a.replay_dir, exist_ok=True)
        env_rep = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", TMP=HERE + "/tmp", TEMP=HERE + "/tmp")
        for arm in arms:
            kind, k = arm.split("_s")
            recf, outd = f"{a.replay_dir}/REC_{arm}.npz", f"{a.replay_dir}/out_{arm}"
            if n_rec(recf) == N_WIN_AGED:
                rec["steps"].append({"step": f"replay_{arm}", "skipped": "record complete"})
                dump()
                continue
            lf = HERE + f"/replay_{arm}.log"
            while n_rec(recf) != N_WIN_AGED:
                low = f_low()
                if low:
                    return low
                try:
                    r = run(f"replay_{arm}", [PY, "-I", NR + "/offset_replay.py", f"{a.out_root}/I10{kind}_{FORM['aged']}_s{k}/argv.txt", outd, recf], lf, a.start_gib, mem=True, env=env_rep, cwd=NR)
                except RuntimeError as e:
                    return f"{e} replay_{arm}"
                rec["steps"].append({"step": f"replay_{arm}", "rc": r["rc"], "wall_s": r["wall_s"], "n_windows": n_rec(recf), "pass": r["rc"] == 0 and n_rec(recf) == N_WIN_AGED})
                dump()
                if r["rc"] != 0 or n_rec(recf) != N_WIN_AGED:
                    return f"STOP_REPLAY {arm}"
            if os.path.isdir(outd):
                assert outd == f"{a.replay_dir}/out_{arm}"
                n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(outd) for f in fs)
                shutil.rmtree(outd)
                open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {outd}  {n} B  (own replay output; the record REC_{arm}.npz is kept; re-creatable by run_bhd_read.py)\n")
        return True

    # ---- 0. P0
    ok0, h, filed = p0()
    rec["steps"].append({"step": "P0", "pass": ok0, "sha256_found": h, "sha256_file_value": filed, "frozen": PREREG_SHA})
    dump()
    if not ok0:
        return finish("STOP_P0 (the prereg's sha256 does not match; every name would read BLOCKED)")
    # ---- 1. argv precondition
    if not argv_diff("argv_diff_start"):
        return finish("STOP_ARGV_DIFF")
    # ---- 2. the steps that need no BHD data: T9r rollouts, T9r replays, C1
    res = rolls(CTL_ARMS)
    if res is not True:
        return finish(res)
    res = replays(CTL_ARMS)
    if res is not True:
        return finish(res)
    c1f = a.rec_dir + "/C1_T9R.json"
    c1 = None
    if os.path.isfile(c1f):
        try:
            c1 = json.load(open(c1f, encoding="utf-8"))
        except ValueError:
            c1 = None
    if not (isinstance(c1, dict) and c1.get("pass") is True):
        r = run("c1", [PY, "-I", HERE + "/bhd_read.py", "--c1-only"], HERE + "/c1_compare.log", 0, env=env_run)
        c1 = json.load(open(c1f, encoding="utf-8")) if os.path.isfile(c1f) else {}
        rec["steps"].append({"step": "c1", "rc": r["rc"], "pass": c1.get("pass"), "per_seed_diff_m": c1.get("per_seed_diff_m"), "D_T9r": (c1.get("D_T9r") or {}).get("D")})
        dump()
        if c1.get("pass") is not True:
            return finish("STOP_C1_FAILED (every name would read BLOCKED; see C1_T9R.json)")
    else:
        rec["steps"].append({"step": "c1", "skipped": "C1_T9R.json already passes"})
        dump()
    # ---- 3. wait for both arms and the chain; nothing BHD below runs before
    t0 = time.time()
    log("waiting for ARM_DONE and the checkpoint of " + ", ".join(ARMS) + " and " + a.chain_rc + " reading RC 0")
    while True:
        cs = chain_state(a.chain_rc)
        if cs.startswith("bad"):
            return finish(f"STOP_CHAIN_RC {cs}")
        miss = [p for p in awaited(a.runs) if not os.path.isfile(p)] + ([a.chain_rc] if cs == "missing" else [])
        if not miss:
            break
        if time.time() - t0 > a.wait_arm_s:
            return finish("STOP_WAITED_OUT_ARMS " + ",".join(miss))
        time.sleep(a.poll_s)
    rec["arms_ready_utc"], rec["arm_done"] = G.now(), {x: open(f"{a.runs}/{x}/ARM_DONE", encoding="utf-8", errors="replace").read().strip()[:200] for x in ARMS}
    dump()
    # ---- 4. argv diff, 5. BHD rollouts (aged first), 6. replays
    if not argv_diff("argv_diff_arms_ready"):
        return finish("STOP_ARGV_DIFF")
    res = rolls(ARMS)
    if res is not True:
        return finish(res)
    res = replays(ARMS)
    if res is not True:
        return finish(res)
    # ---- 7. dv_hat replays (secondary)
    for arm in ARMS:
        kind, k = arm.split("_s")
        resj, outd = f"{DIAG}/DVHAT_BHD_s{k}.json", f"{DIAG}/dv_s{k}"
        try:
            ok_j = json.load(open(resj, encoding="utf-8")).get("rc") == 0 and json.load(open(resj, encoding="utf-8")).get("n_calls", 0) > 0
        except (OSError, ValueError):
            ok_j = False
        if ok_j:
            rec["steps"].append({"step": f"dvhat_{arm}", "skipped": "DVHAT json complete"})
            dump()
            continue
        r = run(f"dvhat_{arm}", [PY, "-I", DIAG + "/dvhat_replay.py", f"{a.out_root}/I10{kind}_{FORM['aged']}_s{k}/argv.txt", outd, resj, "--max-windows", "20"], HERE + f"/dvhat_{arm}.log", a.start_gib, guard=True, mem=True, env=env_run, cwd=NR)
        rec["steps"].append({"step": f"dvhat_{arm}", "rc": r["rc"], "wall_s": r["wall_s"], "pass": r["rc"] == 0 and os.path.isfile(resj)})
        dump()
        if os.path.isdir(outd):
            assert outd == f"{HERE}/diag/dv_s{k}"
            n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(outd) for f in fs)
            shutil.rmtree(outd)
            open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {outd}  {n} B  (own dv_hat replay output; DVHAT_BHD_s{k}.json is kept; re-creatable by run_bhd_read.py)\n")
        if r["rc"] != 0 or not os.path.isfile(resj):
            rec["steps"][-1]["note"] = "SECONDARY not read: the head name will read NOT-READ; the primary is not blocked by it"
            dump()
    # ---- 8. the four families (beside), 9. the read
    lf = HERE + "/reads.log"
    r = run("engine_beside", [PY, "-I", HERE + "/bhd_engine.py"], lf, a.start_gib, guard=True, mem=True, env=dict(env_run))
    rec["steps"].append({"step": "engine_beside", "rc": r["rc"], "wall_s": r["wall_s"], "note": "BESIDE only; a failure is recorded in BESIDE_FAMILIES.json / here and never blocks the primary"})
    dump()

    def read_step(tag):
        r = run(tag, [PY, "-I", HERE + "/bhd_read.py"], lf, a.start_gib, guard=True, mem=True, env=dict(env_run))
        nm = None
        try:
            nm = json.load(open(HERE + "/RESULT_BHD.json", encoding="utf-8")).get("name")
        except Exception:  # noqa: BLE001
            pass
        rec["steps"].append({"step": tag, "rc": r["rc"], "wall_s": r["wall_s"], "name": nm, "pass": r["rc"] == 0, "note": "rc 2 = a control failed (name BLOCKED)"})
        dump()
        return r["rc"], nm

    rc, nm = read_step("read")
    if rc != 0:
        return finish(f"STOP_READ rc {rc} name {nm}")
    # ---- 10. the blind reads, only after HD-LOWERS
    if nm == "HD-LOWERS":
        for kind, mode, k in BLIND:
            res = blind_job(kind, mode, k)
            if res is not True:
                return finish(res)
        rc, nm2 = read_step("read_with_blind")
        if rc != 0:
            return finish(f"STOP_READ rc {rc} name {nm2}")
    else:
        rec["steps"].append({"step": "blind_reads", "skipped": "not run (primary is not HD-LOWERS)", "name": nm})
        dump()
    return finish("READS_DONE")


if __name__ == "__main__":
    sys.exit(main())
