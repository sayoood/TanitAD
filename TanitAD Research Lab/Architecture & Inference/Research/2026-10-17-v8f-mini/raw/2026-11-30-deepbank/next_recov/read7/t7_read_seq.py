"""t7_read_seq.py -- the recov_v1 read sequence, unattended, stopping at the first failure (port of deepbank/read/db_read_seq.py; card PREREG_RECOV_V1 "Read" and "Names").
WAITS (polls every 60 s, by this script, never by a model) for  C:/Users/Admin/lever3/runs/T7_s0/ARM_DONE and T7_s1/ARM_DONE and their train/ckpt_last.pt.  Then, in order:
  0. preconditions, BEFORE waiting: the identity control GREEN and its 1e-9 mutant RED (read7/identity/ZERO_CHECK.json, read7/identity_mutant/ZERO_CHECK.json); after the arms are ready, the REUSE premise
     for T6's banked dumps (env_unchanged_since: no venv package changed after T6's rollouts finished).  If the premise fails, T6 is RE-ROLLED in T7's env as part of step 3 (recorded).
  1. pytest -q test_t7_read.py, the WHOLE file: every test must pass and none may skip (a skip on the memory guard only is "not yet run": wait, rerun).
  2. (none: the identity and mutant controls were run before launch; the driver only checks their records)
  3. the 4 T7 rollouts (r7_roll.py T7_sK AGE), one at a time, aged first, guarded (own process tree killed below --kill-gib free commit; partial folder deleted; max 3 kills); then the 2 CPU replays
     of the aged T7 runs (next_recov/offset_replay.py, as H-ST-OFFSETOBS-1) for the pose-only ADE cell.
  4. the reads: stage (junctions), aged engine read (primary T7 - T6 aged, STRATEGIC, age cost, beside T7 - D3K), frozen readers, decide for each age, the beside cells
     (carried offset at t0, pose-only ADE), then r7_names.py applies the card's names mechanically -> NAMES.json.
Every heavy step waits for TWO readings of free commit >= its floor, 60 s apart (r7_gate).  Record READ_SEQ.json; final status READ_SEQ.done (one line).
usage: python t7_read_seq.py [--dry] [--start-gib 12.5] [--kill-gib 1.0] [--wait-arm-s N] [--wait-mem-s N]"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import r7_gate as G

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
VENV_SP = "C:/Users/Admin/venvs/tanitad/Lib/site-packages"
T6_T1 = DB + "/read/out/t1"
OUT_T1 = HERE + "/out/t1"
RUNS = "C:/Users/Admin/lever3/runs"
ARMS = ["T7_s0", "T7_s1"]
FORM = {"fresh": "RR50E1", "aged": "RR50E1P30"}
DELLOG = DB + "/DELETIONS.log"
REPLAY = HERE + "/replay"
N_WIN_AGED = 1271
MEMSKIP = "free commit below 12 GB (the brief guard)"


def env_unchanged_since(t6_root=T6_T1, site_packages=VENV_SP, python_cfg="C:/Users/Admin/venvs/tanitad/pyvenv.cfg"):
    """the REUSE premise: no package of the venv (dist-info, .pth, egg-link) and not pyvenv.cfg was modified after T6's FIRST finished rollout.  -> (ok, detail)"""
    dones = [os.path.getmtime(p) for p in glob.glob(f"{t6_root}/I10T6_*/T1_DONE")]
    if len(dones) != 4:
        return False, f"{len(dones)} of 4 T6 T1_DONE files"
    first = min(dones)
    ents = [(os.path.getmtime(os.path.join(site_packages, e)), e) for e in os.listdir(site_packages) if e.endswith((".dist-info", ".pth", ".egg-link"))]
    ents.append((os.path.getmtime(python_cfg), "pyvenv.cfg"))
    newest = max(ents)
    ok = newest[0] <= first
    return ok, {"t6_first_done_utc": time.strftime("%FT%TZ", time.gmtime(first)), "newest_venv_entry": newest[1], "newest_venv_entry_utc": time.strftime("%FT%TZ", time.gmtime(newest[0])), "n_entries": len(ents)}


def n_rec(path):
    try:
        import numpy as np
        return len(np.load(path)["ci"])
    except Exception:
        return 0


def inputs_table(arms=ARMS):
    """every input path of the sequence: (path, role, awaited).  awaited=True: not there yet, the driver waits for it by name."""
    rows = []
    for a in arms:
        rows += [(f"{RUNS}/{a}/ARM_DONE", f"{a} training done marker", True), (f"{RUNS}/{a}/train/ckpt_last.pt", f"{a} checkpoint", True)]
    for age in ("fresh", "aged"):
        for k in (0, 1):
            rows.append((f"{T6_T1}/I10T6_{FORM[age]}_s{k}/T1_DONE", f"T6 banked dump ({age} s{k})", False))
            rows.append((f"F:/TanitAD-scratch/rollhist/lever3/read/out/t1/I10D3K_{FORM[age]}_s{k}", f"D3K lever-3 dump ({age} s{k})", False))
    rows += [(f"{NR}/replay/REC_T6_s{k}.npz", f"T6 banked replay record s{k}", False) for k in (0, 1)]
    rows += [(NR + "/RESULT_OFFSET_PROBE.json", "H-ST-OFFSETOBS-1 result (T6 pose-only ADE)", False), (NR + "/offset_replay.py", "replay wrapper (unchanged)", False), (PY, "venv python", False),
             (HERE + "/identity/ZERO_CHECK.json", "identity control record (run_identity.cmd writes it; the driver waits for it)", True),
             (HERE + "/identity_mutant/ZERO_CHECK.json", "mutant control record (run_identity.cmd writes it; the driver waits for it)", True),
             (HERE + "/test_t7_read.py", "read tests", False), (HERE + "/r7_read.py", "read", False), (HERE + "/r7_roll.py", "roll", False), (HERE + "/r7_names.py", "names", False),
             (HERE + "/r7_beside.py", "beside cells", False)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--start-gib", type=float, default=12.5)
    ap.add_argument("--kill-gib", type=float, default=1.0)
    ap.add_argument("--pytest-gib", type=float, default=14.0)
    ap.add_argument("--wait-arm-s", type=int, default=7 * 24 * 3600)
    ap.add_argument("--wait-mem-s", type=int, default=12 * 3600)
    ap.add_argument("--pytest-tries", type=int, default=24)
    ap.add_argument("--pytest-retry-s", type=int, default=600)
    a = ap.parse_args()
    if a.dry:
        bad = 0
        for p, role, awaited in inputs_table():
            ex = os.path.exists(p)
            state = "present" if ex else ("AWAITED (the driver waits for it by name)" if awaited else "MISSING")
            bad += (not ex and not awaited)
            print(f"{state:42s} {role}: {p}")
        ok, detail = env_unchanged_since()
        print("reuse premise (env unchanged since T6's rollouts):", ok, detail)
        sys.path.insert(0, HERE)
        import r7_common  # noqa: F401
        import l3_roll as R
        import r7_roll  # noqa: F401
        d = R.verify()
        t7 = {k: v["PASS"] for k, v in d.items() if k.startswith("T7")}
        print("argv diff vs the box-2 argv of record (T7 arms):", t7, "| T6 arms:", {k: v["PASS"] for k, v in d.items() if k.startswith("T6")})
        bad += not all(d[k]["PASS"] for k in d)
        bad += not ok
        print("DRY", "FAIL" if bad else "OK", f"({bad} problem(s))")
        return 1 if bad else 0
    REC, DONE = HERE + "/READ_SEQ.json", HERE + "/READ_SEQ.done"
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
        log(f"ZZ READ7-SEQ {status} ZZ")
        sys.exit(0 if status == "READS_DONE" else 1)

    env_run = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")

    def run(step, cmd, lf, floor, guard=False, mem=False, env=None, cwd=HERE):
        if mem:
            r, retries = G.run_mem(cmd, lf, cwd, floor, a.kill_gib, a.wait_mem_s, env=env, log=log, on_retry=lambda e: (rec["steps"].append({"step": step, "memory_retry": e}), dump()))
            r["memory_retries"] = len(retries)
            return r
        return G.run_guarded(cmd, lf, cwd, floor, a.kill_gib, a.wait_mem_s, env=env, guard=guard, log=log)

    # ---- 0. preconditions (the controls run_identity.cmd started before this driver; wait for them to finish, by this script, never a model)
    tc = time.time()
    log("waiting for the identity and mutant controls (run_identity.cmd) to finish")
    rc_text = lambda f: (open(f"{HERE}/{f}", encoding="utf-8", errors="replace").read().strip() if os.path.isfile(f"{HERE}/{f}") else None)
    while True:
        both = all(os.path.isfile(f"{HERE}/{n}/ZERO_CHECK.json") for n in ("identity", "identity_mutant"))
        failed = any(rc_text(f) not in (None, "RC 0") for f in ("run_identity.rc", "run_mutant.rc"))
        if (both and rc_text("run_mutant.rc") is not None) or failed:
            break
        if time.time() - tc > a.wait_arm_s:
            finish("STOP_WAITED_OUT_CONTROLS")
        time.sleep(60)
    pre = {}
    for nm, want in (("identity", True), ("identity_mutant", False)):
        p = f"{HERE}/{nm}/ZERO_CHECK.json"
        try:
            z = json.load(open(p, encoding="utf-8"))
            pre[nm] = {"path": p, "EXPECTATION_HOLDS": z.get("EXPECTATION_HOLDS"), "ALL_ZERO": z.get("ALL_ZERO"), "name": z.get("name"), "n_checked": z.get("n_checked"), "n_nonzero": z.get("n_nonzero")}
        except (OSError, ValueError):
            pre[nm] = {"path": p, "EXPECTATION_HOLDS": None}
    rec["steps"].append({"step": "controls_green", "controls": pre, "pass": all(v["EXPECTATION_HOLDS"] is True for v in pre.values())})
    dump()
    if not rec["steps"][-1]["pass"]:
        finish("STOP_CONTROLS_NOT_GREEN identity/mutant")
    # ---- waiting for the arms
    t0 = time.time()
    log("waiting for ARM_DONE and the checkpoint of " + ", ".join(ARMS))
    while True:
        miss = [p for p, _, aw in inputs_table() if aw and p.startswith(RUNS) and not os.path.isfile(p)]
        if not miss:
            break
        if time.time() - t0 > a.wait_arm_s:
            finish("STOP_WAITED_OUT_ARMS " + ",".join(os.path.basename(os.path.dirname(os.path.dirname(m))) if m.endswith(".pt") else os.path.basename(os.path.dirname(m)) for m in miss))
        time.sleep(60)
    rec["arms_ready_utc"], rec["arm_done"] = G.now(), {x: open(f"{RUNS}/{x}/ARM_DONE", encoding="utf-8", errors="replace").read().strip()[:200] for x in ARMS}
    dump()
    ok_env, env_detail = env_unchanged_since()
    rec["steps"].append({"step": "reuse_premise", "reuse_T6_banked_dumps": ok_env, "env": env_detail, "pass": True})
    rec["reroll_t6"] = not ok_env
    dump()
    arms_roll = ARMS + ([] if ok_env else ["T6_s0", "T6_s1"])
    t6_root = T6_T1 if ok_env else OUT_T1
    # ---- 1. the whole test file
    bt = HERE + "/tmp_pytest_seq"
    lf = HERE + "/read_seq_pytest.log"
    for attempt in range(1, a.pytest_tries + 1):
        n0 = len(G.tail(lf, 10**7))
        r = run("pytest", [PY, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", bt, "-rs", "test_t7_read.py"], lf, max(a.start_gib, a.pytest_gib))
        out = G.tail(lf, 10**7)[n0:]
        last = [ln for ln in out.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
        summ = last[-1] if last else ""
        skips = [ln for ln in out.splitlines() if ln.startswith("SKIPPED")]
        ok = bool(r["rc"] == 0 and re.search(r"\d+ passed", summ) and not re.search(r"failed|skipped|error", summ))
        memonly = bool(r["rc"] == 0 and skips and all(MEMSKIP in s for s in skips) and not re.search(r"failed|error", summ))
        if os.path.isdir(bt):
            shutil.rmtree(bt)
            open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {bt}  (read7 pytest --basetemp, own)\n")
        rec["steps"].append({"step": "pytest", "attempt": attempt, "rc": r["rc"], "summary": summ, "skips": skips, "wall_s": r["wall_s"], "start_free_gib": r["start_free_gib"], "min_free_gib": r["min_free_gib"],
                             "pass": ok, "memory_guard_skip_only": memonly})
        dump()
        if ok:
            break
        if not memonly:
            finish("STOP_PYTEST " + summ)
        log(f"pytest attempt {attempt}: engine tests skipped on the memory guard only; retry in {a.pytest_retry_s} s")
        time.sleep(a.pytest_retry_s)
    else:
        finish(f"STOP_PYTEST_MEMSKIP_{a.pytest_tries}X")
    # ---- 3. the rollouts, aged first
    kills = 0
    for age in ("aged", "fresh"):
        for arm in arms_roll:
            kind, k = arm.split("_s")
            d = f"{OUT_T1}/I10{kind}_{FORM[age]}_s{k}"
            lf = HERE + f"/read_seq_roll_{arm}_{age}.log"
            while True:
                if os.path.isfile(d + "/T1_DONE"):
                    rec["steps"].append({"step": f"roll_{arm}_{age}", "skipped": "T1_DONE"})
                    dump()
                    break
                r = run(f"roll_{arm}_{age}", [PY, "-I", HERE + "/r7_roll.py", arm, age], lf, a.start_gib, guard=True, env=env_run)
                t = G.tail(lf, 2500)
                st = {"step": f"roll_{arm}_{age}", "rc": r["rc"], "killed": r["killed"], "wall_s": r["wall_s"], "min_free_gib": r["min_free_gib"], "start_free_gib": r["start_free_gib"], "waited_s": r["waited_s"],
                      "dump_line": ([ln for ln in t.splitlines() if " dump_files " in ln] or [None])[-1]}
                if r["killed"]:
                    kills += 1
                    assert d.startswith(OUT_T1 + "/I10") and os.path.isdir(d), d
                    n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(d) for f in fs)
                    shutil.rmtree(d)
                    open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {d}  {n} B  (own partial rollout killed by the read7 memory guard; retried)\n")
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
    # the CPU replays of the aged T7 runs (pose-only ADE beside cell), as H-ST-OFFSETOBS-1 did for T6
    os.makedirs(REPLAY, exist_ok=True)
    env_rep = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1")        # exactly run_replays.py's environment
    for k in (0, 1):
        recf, outd = f"{REPLAY}/REC_T7_s{k}.npz", f"{REPLAY}/out_T7_s{k}"
        if n_rec(recf) == N_WIN_AGED:
            rec["steps"].append({"step": f"replay_T7_s{k}", "skipped": "record complete"})
            dump()
            continue
        lf = HERE + f"/read_seq_replay_T7_s{k}.log"
        while n_rec(recf) != N_WIN_AGED:
            try:
                r = run(f"replay_T7_s{k}", [PY, "-I", NR + "/offset_replay.py", f"{OUT_T1}/I10T7_{FORM['aged']}_s{k}/argv.txt", outd, recf], lf, a.start_gib, mem=True, env=env_rep, cwd=NR)
            except RuntimeError as e:
                finish(f"{e} replay_T7_s{k}")
            rec["steps"].append({"step": f"replay_T7_s{k}", "rc": r["rc"], "wall_s": r["wall_s"], "n_windows": n_rec(recf), "pass": r["rc"] == 0 and n_rec(recf) == N_WIN_AGED})
            dump()
            if r["rc"] != 0 or n_rec(recf) != N_WIN_AGED:
                finish(f"STOP_REPLAY T7_s{k}")
        if os.path.isdir(outd):
            assert outd == f"{HERE}/replay/out_T7_s{k}"
            n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(outd) for f in fs)
            shutil.rmtree(outd)
            open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {outd}  {n} B  (own replay output; the record REC_T7_s{k}.npz is kept; re-creatable by t7_read_seq.py)\n")
    # ---- 4. the reads
    lf = HERE + "/read_seq_reads.log"
    STG = HERE + "/work/stage"
    r = run("stage", [PY, "-I", HERE + "/r7_read.py", "stage", "--stage", STG, "--t6-t1", t6_root, "--t7-t1", OUT_T1], lf, 0)
    rec["steps"].append({"step": "stage", "rc": r["rc"], "pass": r["rc"] == 0})
    dump()
    if r["rc"]:
        finish("STOP_STAGE")
    r = run("aged_read", [PY, "-I", HERE + "/r7_read.py", "aged", "--stage", STG, "--out", HERE + "/RESULT_AGED.json"], lf, a.start_gib, guard=True, mem=True)
    rec["steps"].append({"step": "aged_read", "rc": r["rc"], "wall_s": r["wall_s"], "out": "RESULT_AGED.json", "pass": r["rc"] == 0})
    dump()
    if r["rc"]:
        finish("STOP_AGED_READ rc %d (2 = a control failed)" % r["rc"])
    FZ = HERE + "/work/frozen"
    r = run("frozen_read", [PY, "-I", HERE + "/r7_read.py", "frozen", "--t1-root", STG, "--out-dir", FZ, "--run"], lf, a.start_gib, guard=True, mem=True)
    rec["steps"].append({"step": "frozen_read", "rc": r["rc"], "wall_s": r["wall_s"], "pass": r["rc"] == 0})
    dump()
    if r["rc"]:
        finish("STOP_FROZEN_READ")
    for age in ("fresh", "aged"):
        q3 = sorted(glob.glob(f"{FZ}/q3_{age}/**/RESULT_Q3*.json", recursive=True))
        hw = sorted(glob.glob(f"{FZ}/hw_{age}/**/RESULT_HEADWAY*.json", recursive=True))
        if len(q3) != 1 or len(hw) != 1:
            rec["steps"].append({"step": f"decide_{age}", "q3": q3, "hw": hw, "pass": False})
            dump()
            finish(f"STOP_DECIDE_INPUTS {age}")
        out = HERE + f"/RESULT_{age.upper()}_DECIDE.json"
        r = run(f"decide_{age}", [PY, "-I", HERE + "/r7_read.py", "decide", "--q3", q3[0], "--hw", hw[0], "--out", out], lf, 0)
        rec["steps"].append({"step": f"decide_{age}", "rc": r["rc"], "q3": q3[0], "hw": hw[0], "out": out, "pass": r["rc"] == 0})
        dump()
        if r["rc"]:
            finish(f"STOP_DECIDE {age}")
    r = run("beside_cells", [PY, "-I", HERE + "/r7_beside.py", "--t7-t1", OUT_T1, "--t6-t1", t6_root, "--rec-t7", f"{REPLAY}/REC_T7_s0.npz", f"{REPLAY}/REC_T7_s1.npz",
                             "--rec-t6", f"{NR}/replay/REC_T6_s0.npz", f"{NR}/replay/REC_T6_s1.npz", "--probe", NR + "/RESULT_OFFSET_PROBE.json", "--out", HERE + "/BESIDE_CELLS.json"], lf, 0)
    rec["steps"].append({"step": "beside_cells", "rc": r["rc"], "out": "BESIDE_CELLS.json", "pass": r["rc"] == 0, "note": "rc 2 = a beside control failed (flagged, names nothing)"})
    dump()
    if r["rc"] not in (0, 2) or not os.path.isfile(HERE + "/BESIDE_CELLS.json"):
        finish("STOP_BESIDE")
    cmd = [PY, "-I", HERE + "/r7_names.py", "--aged", HERE + "/RESULT_AGED.json", "--fresh", HERE + "/RESULT_FRESH_DECIDE.json", "--aged-frozen", HERE + "/RESULT_AGED_DECIDE.json",
           "--beside-cells", HERE + "/BESIDE_CELLS.json", "--out", HERE + "/NAMES.json"]
    r = run("names", cmd, lf, 0)
    nm = json.load(open(HERE + "/NAMES.json")) if r["rc"] == 0 and os.path.isfile(HERE + "/NAMES.json") else {}
    rec["steps"].append({"step": "names", "rc": r["rc"], "name": nm.get("name"), "why": nm.get("why"), "pass": r["rc"] == 0})
    dump()
    if r["rc"]:
        finish("STOP_NAMES")
    finish("READS_DONE")


if __name__ == "__main__":
    main()
