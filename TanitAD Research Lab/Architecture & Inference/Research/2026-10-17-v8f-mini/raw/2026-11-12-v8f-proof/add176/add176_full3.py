#!/usr/bin/env python3
"""add176_full3.py -- card ADD176 + AM1 + AM2 + AM3 (PREREG_V8F_PROOF_ADD176_AM3.md, sha256 7cd92d11...): the resumable FULL stage, frames decoded once OUTSIDE the GPU lock.

A NEW driver beside add176_full2.py (not edited; its helpers are imported, and its c1r2 state in full/STATE.json and full/c1r2.json is not touched). What this file changes:
  (a) c1r3 replaces c1r2 as the preflight, and it runs ONCE: the 100 smoke clips are staged and built, pre-decoded (add176_predecode.py, CPU, no lock), then under the flock E0 and E1_s0
      (add176_encode3.py, compare-only) must reproduce block 0's CTLr tokens / the smoke INT tokens with max abs 0.0 on all 100 clips, then the dropped-frame regression must read red.
      Bytes per decoded frame are recorded. If c1r3's state exists it is reused; it is never re-run to get a better rate (a failed step is a STOP that a relaunch will not retry).
  (b) per block from block 1: build -> predecode -> E0 -> E1_s0 (encode3) -> c5 -> delete that block's predecoded folder (literal path, logged with its size) and its v2ep folder.
  (c) the GPU projection uses encode3 runs only: c1r3's rate before block 1, the cumulative lock-held rate of blocks 1+ from block 2 on. Realised = everything in STATE.json (block 0, c1b,
      c1r2) plus the new steps. Thresholds 18.5 h and 40 h unchanged. The predecode step holds no lock and is not timed into the GPU budget.
  (d) full/AM3_LAUNCH.json (sha256 of predecode, encode3, this driver and the AM3 card) before block 1; a later start must match it.
Predecoded frames live on the pod's container disk under <ADD>/work/full/predecode/<block> (/ and /workspace are the same overlay, st_dev equal: there is no faster local disk;
/dev/shm is RAM and would count against the container memory limit). Predecode refuses (rc 3 -> STOP) if free space < the block's estimated size + 50 GB.
PRIORITY_refcv9 yield, STOP file, flock and SHARING.md posts are add176_run.gpu_step's, as in full2.
Launch: cd /workspace/v8proof/add176 && PYTHONPATH=pylibs nohup setsid nice -n 10 /workspace/v8proof/venv/bin/python code/add176_full3.py < /dev/null > full/full3.out 2>&1 &
No address, port or pod id in this file."""
import argparse, json, os, re, shutil, subprocess, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import add176_core as K
import add176_gate as G
import add176_run as R
import add176_full as F
import add176_full2 as F2

ADD, TAG, FULL, RES, CACHE, UNION = F.ADD, F.TAG, F.FULL, F.RES, F.CACHE, F.UNION
CARD_NAME = "PREREG_V8F_PROOF_ADD176_AM3.md"
CARD_SHA_PREFIX = "7cd92d118a5afa95"
CARD_CANDIDATES = [f"{ADD}/{CARD_NAME}", f"{ADD}/code/{CARD_NAME}"]
STOP_F = f"{ADD}/STOP"
PRE = f"{ADD}/code/add176_predecode.py"
ENC3 = f"{ADD}/code/add176_encode3.py"
DRV3 = f"{ADD}/code/add176_full3.py"
C1R3_DIR = f"{RES}/c1r3"
MANIFEST = F2.MANIFEST
REG_DROP_IDX = F2.REG_DROP_IDX
PRE_BASE = f"{ADD}/work/{TAG}/predecode"
C1R3_STEPS = ("E0", "E1_s0", "regression")


def card_path():
    for p in CARD_CANDIDATES:
        if os.path.isfile(p):
            return p
    F.stop(f"AM3 card not found at {CARD_CANDIDATES}")


# ------------------------------------------------------------------------------------------------ pure helpers (the tests drive these)
def rate_inputs3(st):
    """AM3 section 4: (gpu_s, pairs) the projection's rate is read from: encode3 runs only. Blocks 1+ cumulative once there is one, else c1r3, else (0, 0) = the card's prior.
    Block 0 (encode 1), c1r2 and the encode2 counters are never inputs."""
    if st.get("enc3_clips", 0) > 0:
        return st["enc3_gpu_s"], st["enc3_clips"]
    c = st.get("c1r3")
    if c and c.get("ok") and c.get("pairs", 0) > 0:
        return c["gpu_s_rate"], c["pairs"]
    return 0.0, 0.0


def project3(st, clips_left, runs_left):
    g, n = rate_inputs3(st)
    return K.project_gpu_s(g, n, clips_left, runs_left)


def budget_or_stop3(st, clips_left, runs_left, why):
    proj = project3(st, clips_left, runs_left)
    ok, reason, tot = K.gpu_gate(st["gpu_s"], proj)
    g, n = rate_inputs3(st)
    F.say(f"GPU gate {why}: realised {st['gpu_s'] / 3600:.2f} h + projected {proj / 3600:.2f} h = {tot:.2f} h (stop {K.GPU_STOP_H} h, hard {K.GPU_HARD_H} h); rate {g / n if n else 0:.2f} s/clip-pair from {n:g} pairs"
          f"{'' if n else ' (the card prior; no encode3 data yet)'}")
    if not ok:
        F.stop(f"GPU budget before {why}: {reason}")
    return tot


class C1r3Refuse(Exception):
    pass


def c1r3_todo(st):
    """AM3 section 3: c1r3 runs ONCE. -> list of step names still to run ([] = reuse the recorded state). A step recorded as failed is never retried: raises C1r3Refuse."""
    c = st.get("c1r3")
    if c and c.get("ok"):
        return []
    steps = (c or {}).get("steps", {})
    for name in C1R3_STEPS:
        if steps.get(name, {}).get("ok") is False:
            raise C1r3Refuse(f"c1r3 step {name} already ran and failed; the card runs c1r3 once and it is not re-run in search of a better number")
    return [s for s in C1R3_STEPS if steps.get(s, {}).get("ok") is not True]


def launch_record(paths):
    return {"written": K.stamp(), "files": {os.path.basename(p): K.sha256_file(p) for p in paths}, "card": CARD_NAME}


def write_am3_launch():
    """full/AM3_LAUNCH.json before block 1: sha256 of add176_predecode.py, add176_encode3.py, this driver and the AM3 card. Written once; a later start must match it."""
    p = f"{FULL}/AM3_LAUNCH.json"
    cp = card_path()
    rec = launch_record([PRE, ENC3, DRV3, cp])
    if not rec["files"][CARD_NAME].startswith(CARD_SHA_PREFIX):
        F.stop(f"AM3 card sha256 {rec['files'][CARD_NAME][:16]} is not the frozen {CARD_SHA_PREFIX}")
    if os.path.isfile(p):
        old = json.load(open(p))["files"]
        if old != rec["files"]:
            F.stop(f"AM3_LAUNCH.json differs from the files now on disk: {[k for k in old if old[k] != rec['files'].get(k)]}")
        return old
    json.dump(rec, open(p, "w"), indent=1)
    return rec["files"]


def delete_predecode(path, base=PRE_BASE, log=None):
    """Delete ONE block's predecoded folder: ``path`` must be exactly <base>/<name>, a real directory (not a link), name a plain token. Literal path; logged (path, size). -> bytes."""
    log = log or R.DELETIONS
    name = os.path.basename(path)
    assert os.path.isabs(path) and ".." not in path and re.fullmatch(r"[A-Za-z0-9_]+", name) and path == f"{base.rstrip('/')}/{name}", f"refusing to delete {path}"
    if not os.path.isdir(path) or os.path.islink(path):
        return 0
    size = R.dir_size(path)
    shutil.rmtree(path)
    open(log, "a").write(f"{K.stamp()}\t{path}\t{size} B\tadd176 AM3 predecoded frames (re-creatable from the block's v2ep by add176_predecode.py; both encodes finished)\n")
    return size


# ------------------------------------------------------------------------------------------------ steps
def predecode_args(cf, v2ep, outdir, ledger, summary, bpf=None):
    a = [R.PY, PRE, "--clips", cf, "--v2ep", v2ep, "--manifest", MANIFEST, "--outdir", outdir, "--ledger", ledger, "--summary", summary, "--workers", "3", "--nice", "10"]
    if bpf:
        a += ["--bytes-per-frame", repr(float(bpf))]
    return a


def run_predecode(name, cf, v2ep, bpf=None):
    """CPU only, no GPU lock, niced. -> (summary dict, outdir). rc != 0 is a STOP (rc 3 = the disk check refused)."""
    out = f"{PRE_BASE}/{name}"
    summ = f"{RES}/predecode_{name}.json"
    env = R.env_for("enc"); env["CUDA_VISIBLE_DEVICES"] = "-1"; env["OMP_NUM_THREADS"] = "1"; env["MKL_NUM_THREADS"] = "1"
    t0 = time.time()
    r = subprocess.run(predecode_args(cf, v2ep, out, f"{RES}/predecode_ledger_{name}.jsonl", summ, bpf), env=env, cwd=ADD, stdout=open(f"{ADD}/logs/{TAG}_predecode.log", "a"),
                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    s = json.load(open(summ)) if os.path.isfile(summ) else {}
    F.say(f"{name}: predecode rc {r.returncode} in {time.time() - t0:.0f}s: {s.get('n_decoded_this_run')} clips decoded, {s.get('total_bytes_on_disk', 0) / 1e9:.2f} GB on disk, {s.get('bytes_per_frame')} B/frame")
    if r.returncode != 0:
        F.stop(f"{name}: predecode rc {r.returncode} ({s.get('refused') or 'a clip failed; see logs/full_predecode.log'})")
    return s, out


def enc3_args(cf, pre, enc, mode, cache_union_clips, ledger, result, int_cache=None, drop=None):
    a = [R.PY, ENC3, "--clips", cf, "--predecoded", pre, "--cache-union", cache_union_clips, "--manifest", MANIFEST, "--encoder", enc, "--mode", mode, "--ledger", ledger, "--result", result,
         "--stop", STOP_F]
    if enc != "E0":
        a += ["--lora", F.LORA]
    if int_cache:
        a += ["--int-cache", int_cache]
    if drop:
        a += ["--drop-frame", drop]
    return a


def encode_step3(name, enc, cf, pre):
    arm = "CTLr" if enc == "E0" else "INT"
    res = f"{RES}/{name}_{enc}_int.json"
    args = enc3_args(cf, pre, enc, "int", f"{UNION}/train/clips", f"{RES}/encode_ledger_{enc}_int.jsonl", res, int_cache=CACHE[arm])
    rc, held = R.gpu_step(TAG, f"{TAG}/{name}/{enc}:int", args, f"{ADD}/logs/{TAG}_encode.log", STOP_F)
    return rc, held, res


def run_c1r3(plan, st):
    """AM3 section 3. Runs once; a recorded state is reused, a recorded failure is never retried."""
    todo = c1r3_todo(st)
    if not todo:
        return
    smoke = plan["smoke"]
    root = f"{ADD}/work/{TAG}/c1r3"
    os.makedirs(C1R3_DIR, exist_ok=True)
    c = st.setdefault("c1r3", {"steps": {}})
    c.setdefault("steps", {})
    v2ep = F2.stage_and_build(root, smoke, plan, "c1r3")
    cf = f"{root}/clips.txt"
    open(cf, "w").write("\n".join(smoke) + "\n")
    summ, pre = run_predecode("c1r3", cf, v2ep, c.get("bytes_per_frame"))
    c["bytes_per_frame"], c["frame_dtype"], c["frame_shape"] = summ.get("bytes_per_frame"), summ.get("dtype"), summ.get("frame_shape")
    c["predecode_bytes"], c["predecode_wall_s"] = summ.get("total_bytes_on_disk"), summ.get("wall_s")
    F.save_state(st)
    for enc, arm in (("E0", "CTLr"), ("E1_s0", "INT")):
        if enc not in todo:
            continue
        led, res = f"{C1R3_DIR}/ledger_{enc}.jsonl", f"{C1R3_DIR}/{enc}.json"
        rc, held = R.gpu_step(TAG, f"{TAG}/c1r3/{enc}", enc3_args(cf, pre, enc, "c1", f"{CACHE[arm]}/train/clips", led, res), f"{ADD}/logs/{TAG}_encode.log", STOP_F)
        st["gpu_s"] += held
        c["steps"][enc] = {"held_s": round(held, 1), "rc": rc, "ok": None}; F.save_state(st)
        if rc == 75:
            F.stop(f"c1r3: operator stop file during {enc}")
        if rc != 0:
            c["steps"][enc]["ok"] = False; F.save_state(st)
            F.stop(f"c1r3: {enc} encode3 rc {rc}")
        j = json.load(open(res))
        v = F2.c1r2_verdict(led, smoke)
        c["steps"][enc].update(ok=bool(v["ok"]), frames=j["frames"], encode_s=j["encode_s"], wall_s=j["wall_s"], fps=j["fps"], n_bad=v["n_bad"]); F.save_state(st)
        F.say(f"c1r3 {enc} vs {arm} tokens: ok={v['ok']} n={v['n']} bad={v['n_bad']}; {j['frames']} frames, timed {j['encode_s']} s ({j['fps']} frames/s), wall {j['wall_s']} s, lock held {held:.0f} s")
        if not v["ok"]:
            F.stop(f"c1r3 FAILED for {enc}: encode3 tokens differ from block 0's {arm} tokens: {v['bad'][:2]}")
    if "regression" in todo:
        rc0 = smoke[0]
        rcf = f"{root}/clips_regression.txt"
        open(rcf, "w").write(rc0 + "\n")
        led, res = f"{C1R3_DIR}/ledger_regression.jsonl", f"{C1R3_DIR}/regression.json"
        if os.path.exists(led):
            os.remove(led)                                              # own scratch ledger of this check, literal path
        rc, held = R.gpu_step(TAG, f"{TAG}/c1r3/regression", enc3_args(rcf, pre, "E0", "c1", f"{CACHE['CTLr']}/train/clips", led, res, drop=f"{rc0}:{REG_DROP_IDX}"),
                              f"{ADD}/logs/{TAG}_encode.log", STOP_F)
        st["gpu_s"] += held
        if rc == 75:
            F.save_state(st); F.stop("c1r3: operator stop file during the regression")
        red = F2.regression_reads_red(led, rc0)
        c["steps"]["regression"] = {"clip": rc0, "dropped_frame": REG_DROP_IDX, "rc": rc, "held_s": round(held, 1), "ok": bool(red), "reads_red": bool(red)}; F.save_state(st)
        F.say(f"c1r3 deliberate regression (frame {REG_DROP_IDX} of {rc0} dropped): reads red = {red}")
        if not red:
            F.stop("c1r3: the deliberate regression (one dropped frame) did not read red; the check cannot be trusted")
    held_id = c["steps"]["E0"]["held_s"] + c["steps"]["E1_s0"]["held_s"]
    c.update(ok=True, pairs=len(smoke), gpu_s_rate=round(held_id, 1), rate_s_per_pair=round(held_id / len(smoke), 3), finished=K.stamp())
    F.save_state(st)
    json.dump(c, open(f"{FULL}/c1r3.json", "w"), indent=1)
    F.say(f"c1r3 PASS: lock-held rate {c['rate_s_per_pair']} s per clip pair, {c['bytes_per_frame']} B per decoded frame; realised so far {st['gpu_s'] / 3600:.2f} h")
    n1 = delete_predecode(pre)
    n2 = R.delete_block(TAG, root)
    F.say(f"c1r3 scratch deleted (predecoded {n1} B, block folder {n2} B)")


# ------------------------------------------------------------------------------------------------ block
def do_block3(b, plan, st):
    name = b["name"]
    done_p = f"{FULL}/blocks/{name}.done"
    clips, extra = b["clips"], b["extra"]
    n_left = sum(len(x["clips"]) for x in plan["blocks"] if not os.path.exists(f"{FULL}/blocks/{x['name']}.done"))
    ok, why = K.disk_gate(F.shutil_free())
    if not ok:
        F.stop(f"before {name}: {why}")
    budget_or_stop3(st, n_left, 4, name)
    root = f"{ADD}/work/{TAG}/{name}"
    rec = {"block": name, "n_clips": len(clips), "n_extra": len(extra), "started": K.stamp(), "encode_impl": "add176_encode3"}
    v2ep = F2.stage_and_build(root, clips + extra, plan, name)
    cf = f"{root}/clips.txt"
    open(cf, "w").write("\n".join(clips) + "\n")
    summ, pre = run_predecode(name, cf, v2ep, (st.get("c1r3") or {}).get("bytes_per_frame"))
    rec["predecode"] = {k: summ.get(k) for k in ("n_decoded_this_run", "total_bytes_on_disk", "bytes_per_frame", "wall_s")}
    rec["encode"] = {}
    for enc in ("E0", "E1_s0"):
        rc, held, res = encode_step3(name, enc, cf, pre)
        if rc == 75:
            F.stop(f"{name}: operator stop file during {enc}")
        if rc != 0:
            F.stop(f"{name}: encode {enc} rc {rc}")
        j = json.load(open(res))
        st["gpu_s"] += held; st["enc3_gpu_s"] = st.get("enc3_gpu_s", 0.0) + held; st["enc3_clips"] = st.get("enc3_clips", 0.0) + len(clips) / 2.0
        F.save_state(st)
        rec["encode"][enc] = {"gpu_held_s": round(held, 1), "frames": j["frames"], "fps": j["fps"], "encode_s": j["encode_s"], "wall_s": j.get("wall_s"), "c1_by_part": j["c1_by_part"]}
        F.say(f"{name}: {enc} {j['frames']} frames, {j['fps']} frames/s timed, lock held {held:.0f}s (frames/s held {j['frames'] / max(held, 1e-9):.1f})")
    for arm in K.ARMS:
        r5 = K.c5_check_all(f"{UNION}/train/clips", f"{CACHE[arm]}/train/clips", clips)
        rec.setdefault("c5_block", {})[arm] = {"n": r5["n"], "ok": r5["ok"], "pool_unchanged": len(r5["pool_unchanged"])}
        if not r5["ok"]:
            F.stop(f"{name}: c5 FAILED on {arm}: {r5['failed'][:2]}")
    rec["deleted_predecode_bytes"] = delete_predecode(pre)
    F.say(f"{name}: predecoded folder {pre} deleted ({rec['deleted_predecode_bytes']} B)")
    rec["deleted_bytes"] = R.delete_block(TAG, root)
    rec["finished"] = K.stamp()
    json.dump(rec, open(done_p, "w"), indent=1)
    st["blocks"][name] = {"clips": len(clips), "finished": rec["finished"]}
    F.save_state(st)
    return rec


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args(argv)
    for d in (FULL, f"{FULL}/blocks", f"{ADD}/logs", f"{ADD}/work/{TAG}", PRE_BASE, RES):
        os.makedirs(d, exist_ok=True)
    plan = F.make_plan()
    if a.plan_only:
        print(json.dumps({"blocks": len(plan["blocks"]), "smoke": len(plan["smoke"])}))
        return 0
    if os.path.exists(f"{FULL}/STOP.txt"):
        raise SystemExit(f"{FULL}/STOP.txt exists: read it, fix, set it aside and delete {ADD}/STOP, then relaunch")
    import fcntl
    lk = open(f"{FULL}/driver.lock", "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("another add176 full driver holds the driver lock")
    st = F.load_state()
    from add176_stage import hf_opener
    plan["opener"] = hf_opener()
    F.say(f"ADD176 FULL (AM3 driver add176_full3.py) start pid {os.getpid()}: {len(plan['blocks'])} blocks, resumes after {len(st['blocks'])} done; c1r3 first, then predecode + encode3 from block 1")
    shas = write_am3_launch()
    F.say(f"AM3_LAUNCH.json: {json.dumps({k: v[:16] for k, v in shas.items()})}")
    n_all = len(plan["all"])
    ok, why = K.disk_gate(F.shutil_free())
    if not ok:
        F.stop(why)
    budget_or_stop3(st, n_all - sum(v["clips"] for v in st["blocks"].values()), 4, "start")
    dry = F.preflight_dry(plan)
    try:
        run_c1r3(plan, st)
    except C1r3Refuse as e:
        F.stop(str(e))
    budget_or_stop3(st, n_all - sum(v["clips"] for v in st["blocks"].values()), 4, "block 1 (c1r3 rate)")
    for i, b in enumerate(plan["blocks"]):
        if os.path.exists(f"{FULL}/blocks/{b['name']}.done"):
            continue
        if os.path.exists(STOP_F):
            F.stop("operator stop file before " + b["name"])
        do_block3(b, plan, st)
        if i == 0 or dry is not None:
            F.preflight_join(dry); dry = None
    F.preflight_join(dry)
    n_done = len([x for x in os.listdir(f"{FULL}/blocks") if x.endswith(".done")])
    F.say(f"phase 1 done: {n_done} blocks, GPU realised {st['gpu_s'] / 3600:.2f} h")
    # ---- phase 2
    if not os.path.exists(f"{FULL}/assemble.json"):
        loras = {"INT": F.LORA, "CTLr": None}
        ledgers = {arm: f"{RES}/encode_ledger_{K.ARMS[arm]['encoder']}_int.jsonl" for arm in K.ARMS}
        asm = F.assemble_caches(UNION, CACHE, ledgers, loras)
        json.dump(asm, open(f"{FULL}/assemble.json", "w"), indent=1)
        F.say(f"phase 2: c5 INT {asm['c5']['INT']['PASS']} CTLr {asm['c5']['CTLr']['PASS']} pair {asm['pair']['ok']}")
        if not asm["PASS"]:
            F.stop(f"c5 FAILED: {json.dumps({k: v for k, v in asm.items() if k != 'finish'})[:400]}")
    # ---- phase 3
    runs = F.render_runs()
    gp = f"{FULL}/gate.json"
    if not os.path.exists(gp):
        F.say("phase 3: selfchecks (CPU), c7, gate tokens, deliberate regressions")
        try:
            g = F.gate_phase(runs, CACHE, F.selfcheck_run, F.rh_sha_of, F.tree_shas(), FULL)
        except RuntimeError as e:
            F.stop(f"gate: {e}")
        json.dump(g, open(gp, "w"), indent=1)
        F.say(f"phase 3 PASS: {len(g['tokens'])} tokens, {len(g['regressions'])} deliberate regressions all red on the manifest, c7 clean for {len(g['c7'])} runs")
    g = json.load(open(gp))
    # ---- phase 4
    for i, r in enumerate(runs):
        D = f"{ADD}/run/{r['run']}"
        if os.path.isfile(f"{D}/RUN_RECORD.json"):
            continue
        if os.path.exists(STOP_F):
            F.stop("operator stop file before " + r["run"])
        pr = G.verify(g["tokens"][r["run"]], r["argv_dict"], F.tree_shas(), cache_union=UNION, others=[CACHE[o] for o in CACHE if o != r["arm"]])
        if pr:
            F.stop(f"gate verify {r['run']}: {pr}")
        budget_or_stop3(st, 0, len(runs) - i, r["run"])
        os.makedirs(f"{D}/train", exist_ok=True)
        rc, used, stopped = F.gpu_train(r["run"], [R.PY, "-P", f"{F.TREE}/stack/scripts/v8f_mini_train.py"] + r["argv_dict"]["argv"], f"{D}/train.log")
        st["gpu_s"] += used; st["train_gpu_s"] += used; F.save_state(st)
        if stopped:
            F.stop(f"operator stop file during {r['run']}")
        ck = f"{D}/train/ckpt_last.pt"
        lg = open(f"{D}/train.log", errors="replace").read()
        if rc != 0 or not os.path.isfile(ck) or "DONE {" not in lg:
            F.stop(f"run {r['run']} FAILED rc {rc}; tail {lg[-300:]!r}")
        json.dump({"run": r["run"], "ckpt": ck, "ckpt_sha256": F.sha_f(ck), "argv_sha256": K.argv_sha256(r["argv_dict"]["argv"]), "cache_manifest_sha256": G.manifest_sha(CACHE[r["arm"]]),
                   "gpu_s": round(used), "gpu": "RTX A5000 (pod)", "finished": K.stamp()}, open(f"{D}/RUN_RECORD.json", "w"), indent=1)
        F.say(f"run {r['run']} done: {used / 60:.0f} GPU-min, ckpt sha256 {F.sha_f(ck)[:16]}")
    res = {"finished": K.stamp(), "blocks": n_done, "gpu_h": round(st["gpu_s"] / 3600, 3), "train_gpu_h": round(st["train_gpu_s"] / 3600, 3), "c1r": st["c1r"], "c1r2": st.get("c1r2"),
           "c1r3": st.get("c1r3"), "c1b": st["c1b"],
           "runs": {r["run"]: json.load(open(f"{ADD}/run/{r['run']}/RUN_RECORD.json")) for r in runs}, "regressions": {k: v[:3] for k, v in g["regressions"].items()}}
    json.dump(res, open(f"{FULL}/FULL_RESULT.json", "w"), indent=1)
    open(f"{FULL}/DONE.txt", "w").write(f"{K.stamp()} {n_done} blocks, 4 runs, GPU {st['gpu_s'] / 3600:.2f} h\n")
    open(R.SHARING, "a").write(f"- {K.stamp()} add176 full stage DONE ({st['gpu_s'] / 3600:.2f} GPU-h realised); no GPU held\n")
    F.say("ZZ ADD176 FULL ALL DONE ZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
