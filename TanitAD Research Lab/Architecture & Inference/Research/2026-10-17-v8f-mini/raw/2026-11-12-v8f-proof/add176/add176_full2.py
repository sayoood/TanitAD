#!/usr/bin/env python3
"""add176_full2.py -- card ADD176 + AM1 + AM2 (PREREG_V8F_PROOF_ADD176_AM2.md, sha256 26807502...): the resumable FULL stage, restarted at block 1 with the overlapped encode.

It is a NEW driver beside add176_full.py (which is not edited): everything that AM2 does not change is imported from it (plan, state file, phases 2 to 4, STOP rules for disk and
controls, markers, log). What this file changes, and only this:
  (a) blocks 1+ encode with add176_encode2.py (prefetch + writer thread); block 0 stays as encoded and is skipped from its done-marker;
  (b) preflight c1r2 (AM2 section 3), before block 1: the 100 smoke clips are staged and built again (their frames were deleted with block 0), re-encoded with add176_encode2.py for
      E0 and E1_s0 in compare-only mode against block 0's banked tokens (cache_ctlr for E0, cache_int for E1_s0), max abs 0.0 on every clip, else STOP; plus the deliberate regression
      (one frame of one clip dropped: that clip must FAIL), else STOP. Nothing is written to any cache by c1r2; its scratch is deleted afterwards;
  (c) the GPU projection (AM2 section 4): realised = all lock-held time so far; projected = clips left x the lock-held rate of encode2 runs only (c1r2 before block 1, the cumulative
      rate of blocks 1+ afterwards) + the fine-tunes left; thresholds 18.5 h and 40 h as in AM1;
  (d) full/AM2_LAUNCH.json with the sha256 of add176_encode2.py, this driver and the AM2 card, written before block 1 (by this step, never by hand).
GPU steps keep add176_run.gpu_step's flock / PRIORITY_refcv9 / SHARING / nvidia-smi-apps behaviour. Markers and log are the full stage's (full/, logs/full.log).
Relaunch: cd /workspace/v8proof/add176 && PYTHONPATH=pylibs nohup setsid nice -n 10 /workspace/v8proof/venv/bin/python code/add176_full2.py < /dev/null > full/full2.out 2>&1 &
No address, port or pod id in this file."""
import argparse, json, os, subprocess, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import add176_core as K
import add176_gate as G
import add176_run as R
import add176_full as F

ADD, TAG, FULL, RES, CACHE, UNION = F.ADD, F.TAG, F.FULL, F.RES, F.CACHE, F.UNION
CARD = f"{ADD}/PREREG_V8F_PROOF_ADD176_AM2.md"
CARD_SHA_PREFIX = "268075021f5a4243"
STOP_F = f"{ADD}/STOP"
ENC2 = f"{ADD}/code/add176_encode2.py"
DRV2 = f"{ADD}/code/add176_full2.py"
C1R2_DIR = f"{RES}/c1r2"
MANIFEST = f"{UNION}/train/manifest.jsonl"
REG_DROP_IDX = 50                                                  # the regression drops this cache frame of the first smoke clip


# ------------------------------------------------------------------------------------------------ pure helpers (the tests drive these)
def c1r2_verdict(ledger_path, clips):
    """AM2 section 3: every clip of ``clips`` has an OK record whose comparison with the banked tokens is exactly equal (max abs 0.0, zero unequal values). -> {'ok','n','bad':[...]}"""
    recs = {}
    if os.path.isfile(ledger_path):
        for x in open(ledger_path, encoding="utf-8"):
            if x.strip():
                r = json.loads(x)
                recs[r["clip"]] = r
    bad = []
    for c in clips:
        r = recs.get(c)
        if r is None or r.get("status") != "OK":
            bad.append({"clip": c, "why": "missing" if r is None else f"status {r.get('status')}: {r.get('err', '')[:80]}"})
            continue
        m = r["cmp"]
        if not (m["max_abs"] == 0.0 and m["unequal_fraction"] == 0.0 and m["clips_unequal"] == 0):
            bad.append({"clip": c, "why": f"max_abs {m['max_abs']} unequal_fraction {m['unequal_fraction']}"})
    return {"ok": not bad and len(clips) > 0, "n": len(clips), "bad": bad[:10], "n_bad": len(bad)}


def regression_reads_red(ledger_path, clip):
    """The deliberate regression is red when the dropped-frame clip has no exact OK record."""
    return not c1r2_verdict(ledger_path, [clip])["ok"]


def rate_inputs(st):
    """AM2 section 4: (gpu_s, pairs) the projection's rate is read from. encode2 runs only: blocks 1+ once there is one, else c1r2; (0, 0) = the card's prior (no encode2 data yet)."""
    if st.get("enc2_clips", 0) > 0:
        return st["enc2_gpu_s"], st["enc2_clips"]
    c = st.get("c1r2")
    if c and c.get("pairs", 0) > 0:
        return c["gpu_s_rate"], c["pairs"]
    return 0.0, 0.0


def project2(st, clips_left, runs_left):
    g, n = rate_inputs(st)
    return K.project_gpu_s(g, n, clips_left, runs_left)


def budget_or_stop2(st, clips_left, runs_left, why):
    proj = project2(st, clips_left, runs_left)
    ok, reason, tot = K.gpu_gate(st["gpu_s"], proj)
    g, n = rate_inputs(st)
    F.say(f"GPU gate {why}: realised {st['gpu_s'] / 3600:.2f} h + projected {proj / 3600:.2f} h = {tot:.2f} h (stop {K.GPU_STOP_H} h, hard {K.GPU_HARD_H} h); rate {g / n if n else 0:.2f} s/clip-pair from {n:g} pairs"
          f"{'' if n else ' (the card prior; no encode2 data yet)'}")
    if not ok:
        F.stop(f"GPU budget before {why}: {reason}")
    return tot


def launch_record(paths):
    return {"written": K.stamp(), "files": {os.path.basename(p): K.sha256_file(p) for p in paths}, "card": "PREREG_V8F_PROOF_ADD176_AM2.md"}


def write_am2_launch():
    """full/AM2_LAUNCH.json before block 1: sha256 of add176_encode2.py, this driver and the AM2 card. Written once; a later start must match it (else STOP: delete it only on purpose)."""
    p = f"{FULL}/AM2_LAUNCH.json"
    rec = launch_record([ENC2, DRV2, CARD])
    if not rec["files"]["PREREG_V8F_PROOF_ADD176_AM2.md"].startswith(CARD_SHA_PREFIX):
        F.stop(f"AM2 card sha256 {rec['files']['PREREG_V8F_PROOF_ADD176_AM2.md'][:16]} is not the frozen {CARD_SHA_PREFIX}")
    if os.path.isfile(p):
        old = json.load(open(p))["files"]
        if old != rec["files"]:
            F.stop(f"AM2_LAUNCH.json differs from the files now on disk: {[k for k in old if old[k] != rec['files'].get(k)]}")
        return old
    json.dump(rec, open(p, "w"), indent=1)
    return rec["files"]


# ------------------------------------------------------------------------------------------------ GPU step with encode2
def enc2_args(cf, v2ep, enc, mode, cache_union_clips, ledger, result, int_cache=None, drop=None):
    a = [R.PY, ENC2, "--clips", cf, "--v2ep", v2ep, "--cache-union", cache_union_clips, "--manifest", MANIFEST, "--encoder", enc, "--mode", mode, "--ledger", ledger, "--result", result,
         "--stop", STOP_F]
    if enc != "E0":
        a += ["--lora", F.LORA]
    if int_cache:
        a += ["--int-cache", int_cache]
    if drop:
        a += ["--drop-frame", drop]
    return a


def encode_step2(name, enc, cf, v2ep):
    arm = "CTLr" if enc == "E0" else "INT"
    res = f"{RES}/{name}_{enc}_int.json"
    args = enc2_args(cf, v2ep, enc, "int", f"{UNION}/train/clips", f"{RES}/encode_ledger_{enc}_int.jsonl", res, int_cache=CACHE[arm])
    rc, held = R.gpu_step(TAG, f"{TAG}/{name}/{enc}:int", args, f"{ADD}/logs/{TAG}_encode.log", STOP_F)
    return rc, held, res


# ------------------------------------------------------------------------------------------------ c1r2
def stage_and_build(root, clips, plan, tag_note):
    import add176_stage as S
    stage_root, v2ep = f"{root}/stage", f"{root}/v2ep"
    os.makedirs(v2ep, exist_ok=True)
    ok_p = f"{root}/BUILD_OK.json"
    if os.path.exists(ok_p):
        return v2ep
    rows, wall, nbytes, nok = S.stage_block(clips, plan["chunk_of"], stage_root, plan["opener"], 4, f"{RES}/stage_ledger.jsonl")
    F.say(f"{tag_note}: staged {nok}/{len(clips)} in {wall:.0f}s")
    if nok != len(clips):
        F.stop(f"{tag_note}: stage failed for {len(clips) - nok} clips: {[r for r in rows if r.get('status') != 'OK'][:3]}")
    bf = f"{root}/build_clips.txt"
    open(bf, "w").write("\n".join(clips) + "\n")
    t0 = time.time()
    r = subprocess.run([R.PY, f"{ADD}/code/add176_build.py", "--root", stage_root, "--clips", bf, "--out", v2ep, "--ledger", f"{RES}/build_ledger.jsonl", "--workers", "4"],
                       env=R.env_for("build"), cwd=ADD, stdout=open(f"{ADD}/logs/{TAG}_build.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    F.say(f"{tag_note}: built rc {r.returncode} in {time.time() - t0:.0f}s")
    if r.returncode != 0:
        F.stop(f"{tag_note}: build failed rc {r.returncode}")
    json.dump({"rc": 0}, open(ok_p, "w"))
    return v2ep


def run_c1r2(plan, st):
    """AM2 section 3. Compare-only re-encodes of the smoke clips against block 0's banked tokens, the deliberate regression, the rate. Any failure is a STOP."""
    if st.get("c1r2") and st["c1r2"].get("ok"):
        return
    smoke = plan["smoke"]
    root = f"{ADD}/work/{TAG}/c1r2"
    os.makedirs(C1R2_DIR, exist_ok=True)
    v2ep = stage_and_build(root, smoke, plan, "c1r2")
    cf = f"{root}/clips.txt"
    open(cf, "w").write("\n".join(smoke) + "\n")
    out = {"held_s": {}, "frames": {}, "encode_s": {}, "wall_s": {}, "verdict": {}}
    held_all = 0.0
    for enc, arm in (("E0", "CTLr"), ("E1_s0", "INT")):
        led, res = f"{C1R2_DIR}/ledger_{enc}.jsonl", f"{C1R2_DIR}/{enc}.json"
        rc, held = R.gpu_step(TAG, f"{TAG}/c1r2/{enc}", enc2_args(cf, v2ep, enc, "c1", f"{CACHE[arm]}/train/clips", led, res), f"{ADD}/logs/{TAG}_encode.log", STOP_F)
        st["gpu_s"] += held; held_all += held; F.save_state(st)
        if rc == 75:
            F.stop(f"c1r2: operator stop file during {enc}")
        if rc != 0:
            F.stop(f"c1r2: {enc} encode2 rc {rc}")
        j = json.load(open(res))
        v = c1r2_verdict(led, smoke)
        out["held_s"][enc], out["frames"][enc], out["encode_s"][enc], out["wall_s"][enc], out["verdict"][enc] = round(held, 1), j["frames"], j["encode_s"], j["wall_s"], v
        F.say(f"c1r2 {enc} vs {arm} tokens: ok={v['ok']} n={v['n']} bad={v['n_bad']}; {j['frames']} frames, timed {j['encode_s']} s, wall {j['wall_s']} s, lock held {held:.0f} s")
        if not v["ok"]:
            F.stop(f"c1r2 FAILED for {enc}: encode2 tokens differ from block 0's {arm} tokens: {v['bad'][:2]}")
    # the deliberate regression: one frame of one clip dropped -> that clip must read red
    rc0 = smoke[0]
    rcf = f"{root}/clips_regression.txt"
    open(rcf, "w").write(rc0 + "\n")
    led, res = f"{C1R2_DIR}/ledger_regression.jsonl", f"{C1R2_DIR}/regression.json"
    if os.path.exists(led):
        os.remove(led)                                                  # own scratch ledger of this check, literal path
    rc, held = R.gpu_step(TAG, f"{TAG}/c1r2/regression", enc2_args(rcf, v2ep, "E0", "c1", f"{CACHE['CTLr']}/train/clips", led, res, drop=f"{rc0}:{REG_DROP_IDX}"), f"{ADD}/logs/{TAG}_encode.log", STOP_F)
    st["gpu_s"] += held; F.save_state(st)
    if rc == 75:
        F.stop("c1r2: operator stop file during the regression")
    red = regression_reads_red(led, rc0)
    out["regression"] = {"clip": rc0, "dropped_frame": REG_DROP_IDX, "rc": rc, "reads_red": red, "held_s": round(held, 1)}
    F.say(f"c1r2 deliberate regression (frame {REG_DROP_IDX} of {rc0} dropped): reads red = {red}")
    if not red:
        F.stop("c1r2: the deliberate regression (one dropped frame) did not read red; the check cannot be trusted")
    # the rate: lock-held seconds of the two identity runs per clip pair (the regression run is excluded; its time is in gpu_s)
    out.update(ok=True, pairs=len(smoke), gpu_s_rate=round(sum(out["held_s"].values()), 1), rate_s_per_pair=round(sum(out["held_s"].values()) / len(smoke), 3), finished=K.stamp())
    st["c1r2"] = out; F.save_state(st)
    json.dump(out, open(f"{FULL}/c1r2.json", "w"), indent=1)
    F.say(f"c1r2 PASS: lock-held rate {out['rate_s_per_pair']} s per clip pair; realised so far {st['gpu_s'] / 3600:.2f} h")
    del_root = R.delete_block(TAG, root)
    F.say(f"c1r2 scratch deleted ({del_root} B)")


# ------------------------------------------------------------------------------------------------ block
def do_block2(b, plan, st):
    name = b["name"]
    done_p = f"{FULL}/blocks/{name}.done"
    clips, extra = b["clips"], b["extra"]
    n_left = sum(len(x["clips"]) for x in plan["blocks"] if not os.path.exists(f"{FULL}/blocks/{x['name']}.done"))
    ok, why = K.disk_gate(F.shutil_free())
    if not ok:
        F.stop(f"before {name}: {why}")
    budget_or_stop2(st, n_left, 4, name)
    root = f"{ADD}/work/{TAG}/{name}"
    rec = {"block": name, "n_clips": len(clips), "n_extra": len(extra), "started": K.stamp(), "encode_impl": "add176_encode2"}
    v2ep = stage_and_build(root, clips + extra, plan, name)
    cf = f"{root}/clips.txt"
    open(cf, "w").write("\n".join(clips) + "\n")
    rec["encode"] = {}
    for enc in ("E0", "E1_s0"):
        rc, held, res = encode_step2(name, enc, cf, v2ep)
        if rc == 75:
            F.stop(f"{name}: operator stop file during {enc}")
        if rc != 0:
            F.stop(f"{name}: encode {enc} rc {rc}")
        j = json.load(open(res))
        st["gpu_s"] += held; st["enc2_gpu_s"] = st.get("enc2_gpu_s", 0.0) + held; st["enc2_clips"] = st.get("enc2_clips", 0.0) + len(clips) / 2.0
        F.save_state(st)
        rec["encode"][enc] = {"gpu_held_s": round(held, 1), "frames": j["frames"], "fps": j["fps"], "encode_s": j["encode_s"], "wall_s": j.get("wall_s"), "c1_by_part": j["c1_by_part"]}
        F.say(f"{name}: {enc} {j['frames']} frames, {j['fps']} frames/s timed, lock held {held:.0f}s (frames/s held {j['frames'] / max(held, 1e-9):.1f})")
    for arm in K.ARMS:
        r5 = K.c5_check_all(f"{UNION}/train/clips", f"{CACHE[arm]}/train/clips", clips)
        rec.setdefault("c5_block", {})[arm] = {"n": r5["n"], "ok": r5["ok"], "pool_unchanged": len(r5["pool_unchanged"])}
        if not r5["ok"]:
            F.stop(f"{name}: c5 FAILED on {arm}: {r5['failed'][:2]}")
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
    for d in (FULL, f"{FULL}/blocks", f"{ADD}/logs", f"{ADD}/work/{TAG}", RES):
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
    F.say(f"ADD176 FULL (AM2 driver add176_full2.py) start pid {os.getpid()}: {len(plan['blocks'])} blocks, resumes after {len(st['blocks'])} done; c1r2 first, then encode2 from block 1")
    shas = write_am2_launch()
    F.say(f"AM2_LAUNCH.json: {json.dumps({k: v[:16] for k, v in shas.items()})}")
    n_all = len(plan["all"])
    ok, why = K.disk_gate(F.shutil_free())
    if not ok:
        F.stop(why)
    budget_or_stop2(st, n_all - sum(v["clips"] for v in st["blocks"].values()), 4, "start")
    dry = F.preflight_dry(plan)
    run_c1r2(plan, st)
    for i, b in enumerate(plan["blocks"]):
        if os.path.exists(f"{FULL}/blocks/{b['name']}.done"):
            continue
        if os.path.exists(STOP_F):
            F.stop("operator stop file before " + b["name"])
        do_block2(b, plan, st)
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
        budget_or_stop2(st, 0, len(runs) - i, r["run"])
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
    res = {"finished": K.stamp(), "blocks": n_done, "gpu_h": round(st["gpu_s"] / 3600, 3), "train_gpu_h": round(st["train_gpu_s"] / 3600, 3), "c1r": st["c1r"], "c1r2": st.get("c1r2"), "c1b": st["c1b"],
           "runs": {r["run"]: json.load(open(f"{ADD}/run/{r['run']}/RUN_RECORD.json")) for r in runs}, "regressions": {k: v[:3] for k, v in g["regressions"].items()}}
    json.dump(res, open(f"{FULL}/FULL_RESULT.json", "w"), indent=1)
    open(f"{FULL}/DONE.txt", "w").write(f"{K.stamp()} {n_done} blocks, 4 runs, GPU {st['gpu_s'] / 3600:.2f} h\n")
    open(R.SHARING, "a").write(f"- {K.stamp()} add176 full stage DONE ({st['gpu_s'] / 3600:.2f} GPU-h realised); no GPU held\n")
    F.say("ZZ ADD176 FULL ALL DONE ZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
