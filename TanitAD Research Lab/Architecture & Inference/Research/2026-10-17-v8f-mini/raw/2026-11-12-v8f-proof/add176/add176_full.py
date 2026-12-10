#!/usr/bin/env python3
"""add176_full.py -- card ADD176 + AM1 (PREREG_V8F_PROOF_ADD176_AM1.md, sha256 1fd65bf9...): the resumable FULL stage on the pod.

  phase 1  per block (head block first, then <= 300 clips): stage -> build (production builder, 4 workers) -> encode E0 (writes the CTLr cache) -> encode E1_s0 (writes the INT cache)
           -> [head block only: c1r (smoke E0 reproduced), c1b (E1_s0 vs box 2's banked hashes)] -> c5 per block on both caches -> delete the block's camera and frames -> done-marker.
           The frames are deleted only after BOTH encodes (AM1 section 2).
  phase 2  finish both manifests, c5 over all 14,512 clips for both caches, same clip list / order / n_frames across them.
  phase 3  argv (CTL_s<b> with only --cache-dir and --out changed), selfcheck (CPU), c7, a gate token per run with its cache's manifest sha256 bound in, and the deliberate regressions
           (each arm's argv at cache_union and at the other arm's cache must FAIL on the manifest).
  phase 4  the four fine-tunes in the order INT_s0, CTLr_s0, INT_s1, CTLr_s1, each under the GPU flock, yielding to PRIORITY_refcv9.
STOP rules (AM1 section 5): realised + projected pod GPU > 18.5 h or > 40 h; pod free disk < 40 GB before a block; any c1r or c5 failure. A STOP writes <ADD>/full/STOP.txt and exits 1.
Operator stop request: touch <ADD>/STOP (the driver ends after the step in hand and writes STOP.txt). Markers: <ADD>/full/{STOP.txt, DONE.txt, heartbeat.txt, STATE.json, FULL_RESULT.json}.
Relaunch after a STOP: fix, delete <ADD>/full/STOP.txt and <ADD>/STOP, run the same command (finished blocks and runs are skipped).
  PYTHONPATH=pylibs nohup setsid nice -n 10 /workspace/v8proof/venv/bin/python code/add176_full.py < /dev/null > full/full.out 2>&1 &
No address, port or pod id in this file; the HF token is read in place by add176_stage.hf_opener only."""
import argparse, hashlib, json, os, subprocess, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import add176_core as K
import add176_gate as G
import add176_finish as FIN
import add176_c5 as C5
import add176_argv as AV
import add176_run as R

ADD = R.ADD
UNION = R.UNION
TAG = "full"
FULL = f"{ADD}/full"
TREE = "/workspace/v8proof/tree_b2"
RH_DIR = "/workspace/v8proof/rh"
CTL_ARGV = "/workspace/v8proof/run/argv"
CACHE = {arm: f"{ADD}/{v['cache']}" for arm, v in K.ARMS.items()}
LORA = f"{ADD}/enc/encdist/E1_s0/lora_head_E1_s0.pt"
SEL = f"{ADD}/enc/ref/S2_SEL.npz"
SMOKE_CLIPS = f"{ADD}/smoke/smoke_clips.txt"
SMOKE_LEDGER_E0 = f"{ADD}/res/smoke/encode_ledger_E0_c1.jsonl"
SMOKE_INT = f"{ADD}/smoke/cache_int"
PATCHED = ["stack/scripts/v8f_mini_train.py", "stack/tanitad/models/v8f_mini.py", "stack/tanitad/models/hjepa.py", "stack/tanitad/data/v8f_mini_data.py",
           "stack/scripts/v8f_wm_aux_export.py", "stack/tanitad/data/leadspeed.py"]
STATE_P = f"{FULL}/STATE.json"
RES = f"{ADD}/res/{TAG}"


def say(m):
    R.say(TAG, m)
    try:
        open(f"{FULL}/heartbeat.txt", "w").write(f"{K.stamp()} pid {os.getpid()} {m[:160]}\n")
    except OSError:
        pass


def stop(why):
    say(f"ZZ ADD176 FULL STOP ZZ {why}")
    open(f"{FULL}/STOP.txt", "w").write(f"{K.stamp()} {why}\n")
    open(R.SHARING, "a").write(f"- {K.stamp()} add176 full stage STOPPED ({why[:120]}); no GPU held\n")
    sys.exit(1)


def load_state():
    if os.path.isfile(STATE_P):
        return json.load(open(STATE_P))
    return {"gpu_s": 0.0, "enc_gpu_s": 0.0, "enc_clips": 0, "train_gpu_s": 0.0, "blocks": {}, "c1r": None, "c1b": None, "started": K.stamp()}


def save_state(st):
    tmp = STATE_P + ".part"
    json.dump(st, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE_P)


def sha_f(p):
    return K.sha256_file(p)


def tree_shas():
    return {p: sha_f(f"{TREE}/{p}") for p in PATCHED}


# ------------------------------------------------------------------------------------------------ plan
def make_plan():
    import numpy as np
    import pandas as pd
    rows = K.read_manifest(f"{UNION}/train/manifest.jsonl")
    all_clips = [r["clip"] for r in rows]
    smoke = [x.strip() for x in open(SMOKE_CLIPS) if x.strip()]
    sel = np.load(SEL, allow_pickle=True)
    c1b = sorted(set(map(str, sel["MID_clips"])) | set(map(str, sel["FAR_clips"])))
    ci = pd.read_parquet(f"{ADD}/meta/clip_index.parquet")
    need = set(all_clips) | set(c1b)
    miss = [c for c in need if c not in ci.index]
    if miss:
        raise SystemExit(f"{len(miss)} clips are not in NVIDIA clip_index.parquet")
    chunk_of = {c: int(ci.loc[c, "chunk"]) for c in need}
    plan = K.plan_full(all_clips, smoke, c1b, K.BLOCK, key=lambda c: chunk_of[c])
    blocks = [{"name": K.block_name(0), "clips": plan["head"], "extra": plan["extra"]}]
    blocks += [{"name": K.block_name(i + 1), "clips": b, "extra": []} for i, b in enumerate(plan["rest"])]
    flat = sum((b["clips"] for b in blocks), [])
    assert len(flat) == len(set(flat)) == len(all_clips) and set(flat) == set(all_clips), "the plan does not cover the 14,512 clips exactly once"
    return {"blocks": blocks, "chunk_of": chunk_of, "smoke": smoke, "c1b": c1b, "all": all_clips}


# ------------------------------------------------------------------------------------------------ GPU helpers
def encode_step(name, enc, cf, v2ep, clips_n):
    lora = None if enc == "E0" else LORA
    arm = "CTLr" if enc == "E0" else "INT"
    res = f"{RES}/{name}_{enc}_int.json"
    args = [R.PY, f"{ADD}/code/add176_encode.py", "--clips", cf, "--v2ep", v2ep, "--cache-union", f"{UNION}/train/clips", "--manifest", f"{UNION}/train/manifest.jsonl", "--encoder", enc,
            "--mode", "int", "--int-cache", CACHE[arm], "--ledger", f"{RES}/encode_ledger_{enc}_int.jsonl", "--result", res, "--stop", f"{ADD}/STOP"]
    if lora:
        args += ["--lora", lora]
    rc, held = R.gpu_step(TAG, f"{TAG}/{name}/{enc}:int", args, f"{ADD}/logs/{TAG}_encode.log", f"{ADD}/STOP")
    return rc, held, res


def gpu_train(name, args, log):
    """pod_chain.gpu_job's protocol for a trainer: flock, no compute apps, PRIORITY_refcv9 stops it (SIGTERM; it resumes from ckpt_last.pt), the stop file ends it. -> (rc, gpu_s, stopped)."""
    import fcntl
    import signal
    used = 0.0
    while True:
        while os.path.exists(R.PRIO) and not os.path.exists(f"{ADD}/STOP"):
            say(f"{name}: PRIORITY_refcv9 present, waiting"); time.sleep(120)
        if os.path.exists(f"{ADD}/STOP"):
            return None, used, True
        fd = open(R.LOCK, "a")
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            if os.path.exists(R.PRIO):
                continue
            apps = R.compute_apps()
            if apps:
                say(f"{name}: lock held but nvidia-smi shows compute apps {apps}; waiting"); time.sleep(120); continue
            t0 = time.time()
            open(R.SHARING, "a").write(f"- {K.stamp()} add176 full stage: GPU start {name} (fine-tune, ~17 GPU-min) under the flock; stops for PRIORITY_refcv9, resumes from its checkpoint\n")
            yielded = stopped = False
            with open(log, "a") as fh:
                p = subprocess.Popen(args, env=R.env_for("train"), cwd=f"{TREE}/stack/scripts", stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                while p.poll() is None:
                    time.sleep(20)
                    if os.path.exists(R.PRIO) or os.path.exists(f"{ADD}/STOP"):
                        stopped = os.path.exists(f"{ADD}/STOP")
                        say(f"{name}: {'stop file' if stopped else 'PRIORITY_refcv9 appeared'}; stopping the trainer (resumes from ckpt_last.pt)")
                        p.send_signal(signal.SIGTERM)
                        try:
                            p.wait(120)
                        except subprocess.TimeoutExpired:
                            p.kill(); p.wait()
                        yielded = True
            dt = time.time() - t0
            used += dt
            open(R.SHARING, "a").write(f"- {K.stamp()} add176 full stage: GPU end {name} rc {p.returncode}, realised {dt:.0f} s, flock released\n")
            if stopped:
                return None, used, True
            if not yielded:
                return p.returncode, used, False
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN); fd.close()


def budget_or_stop(st, clips_left, runs_left, why):
    proj = K.project_gpu_s(st["enc_gpu_s"], st["enc_clips"], clips_left, runs_left)
    ok, reason, tot = K.gpu_gate(st["gpu_s"], proj)
    say(f"GPU gate {why}: realised {st['gpu_s'] / 3600:.2f} h + projected {proj / 3600:.2f} h = {tot:.2f} h (stop {K.GPU_STOP_H} h, hard {K.GPU_HARD_H} h)")
    if not ok:
        stop(f"GPU budget before {why}: {reason}")
    return tot


# ------------------------------------------------------------------------------------------------ block
def do_block(b, plan, st):
    name = b["name"]
    done_p = f"{FULL}/blocks/{name}.done"
    clips, extra = b["clips"], b["extra"]
    n_left = sum(len(x["clips"]) for x in plan["blocks"] if not os.path.exists(f"{FULL}/blocks/{x['name']}.done"))
    ok, why = K.disk_gate(shutil_free())
    if not ok:
        stop(f"before {name}: {why}")
    budget_or_stop(st, n_left, 4, name)
    root = f"{ADD}/work/{TAG}/{name}"
    stage_root, v2ep = f"{root}/stage", f"{root}/v2ep"
    os.makedirs(v2ep, exist_ok=True)
    rec = {"block": name, "n_clips": len(clips), "n_extra": len(extra), "started": K.stamp()}
    cf = f"{root}/clips.txt"
    build_ok = f"{root}/BUILD_OK.json"
    if not os.path.exists(build_ok):
        import add176_stage as S
        allb = clips + extra
        rows, wall, nbytes, nok = S.stage_block(allb, plan["chunk_of"], stage_root, plan["opener"], 4, f"{RES}/stage_ledger.jsonl")
        rec["stage"] = {"ok": nok, "wall_s": round(wall, 1), "bytes": nbytes, "MB_per_s": round(nbytes / 1e6 / max(wall, 1e-9), 2)}
        say(f"{name}: staged {nok}/{len(allb)} in {wall:.0f}s ({rec['stage']['MB_per_s']} MB/s)")
        if nok != len(allb):
            stop(f"{name}: stage failed for {len(allb) - nok} clips: {[r for r in rows if r.get('status') != 'OK'][:3]}")
        bf = f"{root}/build_clips.txt"
        open(bf, "w").write("\n".join(allb) + "\n")
        t0 = time.time()
        r = subprocess.run([R.PY, f"{ADD}/code/add176_build.py", "--root", stage_root, "--clips", bf, "--out", v2ep, "--ledger", f"{RES}/build_ledger.jsonl", "--workers", "4"],
                           env=R.env_for("build"), cwd=ADD, stdout=open(f"{ADD}/logs/{TAG}_build.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        rec["build"] = {"rc": r.returncode, "wall_s": round(time.time() - t0, 1), "clips_per_h": round(len(allb) / max(time.time() - t0, 1e-9) * 3600, 1)}
        say(f"{name}: built rc {r.returncode} in {rec['build']['wall_s']}s ({rec['build']['clips_per_h']} clips/h)")
        if r.returncode != 0:
            stop(f"{name}: build failed rc {r.returncode}")
        json.dump(rec["build"], open(build_ok, "w"))
    open(cf, "w").write("\n".join(clips) + "\n")
    rec["encode"] = {}
    for enc in ("E0", "E1_s0"):                                     # E0 writes the CTLr cache, E1_s0 the INT cache; the frames stay until both are done
        rc, held, res = encode_step(name, enc, cf, v2ep, len(clips))
        if rc == 75:
            stop(f"{name}: operator stop file during {enc}")
        if rc != 0:
            stop(f"{name}: encode {enc} rc {rc}")
        j = json.load(open(res))
        st["gpu_s"] += held; st["enc_gpu_s"] += held; st["enc_clips"] += len(clips) / 2.0          # two encodes per clip: the rate is per clip of the PAIR
        save_state(st)
        rec["encode"][enc] = {"gpu_held_s": round(held, 1), "frames": j["frames"], "fps": j["fps"], "c1_by_part": j["c1_by_part"]}
        say(f"{name}: {enc} {j['frames']} frames, {j['fps']} frames/s, held {held:.0f}s")
    if name == K.block_name(0):
        head_checks(rec, plan, st, v2ep)
    for arm in K.ARMS:                                              # c5 per block, both caches: STOP on the first failure
        r5 = K.c5_check_all(f"{UNION}/train/clips", f"{CACHE[arm]}/train/clips", clips)
        rec.setdefault("c5_block", {})[arm] = {"n": r5["n"], "ok": r5["ok"], "pool_unchanged": len(r5["pool_unchanged"])}
        if not r5["ok"]:
            stop(f"{name}: c5 FAILED on {arm}: {r5['failed'][:2]}")
    rec["deleted_bytes"] = R.delete_block(TAG, root)
    rec["finished"] = K.stamp()
    json.dump(rec, open(done_p, "w"), indent=1)
    st["blocks"][name] = {"clips": len(clips), "finished": rec["finished"]}
    save_state(st)
    return rec


def shutil_free():
    import shutil
    return shutil.disk_usage(ADD).free


def head_checks(rec, plan, st, v2ep):
    """Block 0 only: c1r (AM1 section 4: STOP on failure) and c1b (reported; an instrument error is logged, not a STOP)."""
    smoke = plan["smoke"]
    r1 = K.c1r_check(f"{RES}/encode_ledger_E0_int.jsonl", SMOKE_LEDGER_E0, smoke)
    # information beside it: the smoke's INT tokens (E1_s0) against this run's, directly (those files were kept)
    mx, n_eq = 0.0, 0
    for c in smoke:
        a = K.load_clip(f"{SMOKE_INT}/train/clips/{c}.pt")["pool4x10"].float()
        b = K.load_clip(f"{CACHE['INT']}/train/clips/{c}.pt")["pool4x10"].float()
        d = float((a - b).abs().max())
        mx = max(mx, d); n_eq += int(d == 0.0)
    r1["E1_s0_vs_smoke"] = {"clips": len(smoke), "clips_exactly_equal": n_eq, "max_abs": mx}
    st["c1r"] = r1; save_state(st)
    json.dump(r1, open(f"{FULL}/c1r.json", "w"), indent=1)
    say(f"c1r: ok={r1['ok']} on {r1['n']} smoke clips, mismatches {len(r1['mismatch'])}; E1_s0 vs smoke tokens max abs {mx}")
    if not r1["ok"]:
        stop(f"c1r FAILED: CTLr's E0 tokens of the smoke clips differ from the smoke's ({len(r1['mismatch'])} of {r1['n']} clips)")
    out = f"{RES}/c1b"
    os.makedirs(out, exist_ok=True)
    args = [R.PY, f"{ADD}/code/add176_c1b.py", "--arm", "E1_s0", "--lora", LORA, "--sel", SEL, "--v2ep", v2ep, "--out", out, "--bins", "MID,FAR", "--device", "cuda",
            "--ref-sha"] + [f"{k}={v}" for k, v in K.C1B_REF_SHA.items()]
    rc, held = R.gpu_step(TAG, f"{TAG}/block_0000/c1b", args, f"{ADD}/logs/{TAG}_c1b.log", f"{ADD}/STOP")
    st["gpu_s"] += held; save_state(st)
    if rc == 75:
        stop("operator stop file during c1b")
    try:
        c1b = json.load(open(f"{out}/c1b.json"))
    except (OSError, ValueError):
        c1b = {"error": f"no c1b.json, rc {rc}"}
    c1b["rc"] = rc
    st["c1b"] = c1b; save_state(st)
    say(f"c1b: rc {rc} (0 = identical to box 2's banked hashes; 1 = not identical, reported beside c1) {json.dumps(c1b)[:300]}")
    for f in ("DEP4_MID.f16", "DEP4_FAR.f16"):                     # own temp, re-creatable, literal path, logged
        p = f"{out}/{f}"
        if os.path.isfile(p):
            sz = os.path.getsize(p); os.remove(p)
            open(R.DELETIONS, "a").write(f"{K.stamp()}\t{p}\t{sz} B\tadd176 c1b token file (sha256 recorded in c1b.json; re-creatable)\n")


# ------------------------------------------------------------------------------------------------ phases 2 and 3 (importable: the tests drive them on small caches)
def assemble_caches(union, caches, ledgers, loras, clips=None):
    """Phase 2: finish both manifests, c5 over all clips of both caches, the pair check. -> dict with 'PASS' and the parts. Raises nothing; the caller stops on PASS False."""
    out = {"finish": {}, "c5": {}}
    for arm in K.ARMS:
        out["finish"][arm] = FIN.build(caches[arm], union, K.ARMS[arm]["encoder"], loras.get(arm), [ledgers[arm]], hybrid=False)
        out["c5"][arm] = C5.run(union, caches[arm], clips)
        out["c5"][arm]["pool_unchanged"] = len(out["c5"][arm]["pool_unchanged"])
    out["pair"] = K.c5_pair_check(f"{caches['INT']}/train/manifest.jsonl", f"{caches['CTLr']}/train/manifest.jsonl")
    out["PASS"] = bool(all(out["c5"][a]["PASS"] for a in K.ARMS) and out["pair"]["ok"])
    return out


def gate_phase(runs, caches, selfcheck_fn, rh_sha_of, tree_shas_now, dest, union=UNION):
    """Phase 3. runs: [{'run','arm','b','argv_dict'}]. selfcheck_fn(run_dict, outdir) -> rc (writes <outdir>/selfcheck.json). For every run: selfcheck, c7, a token binding the run's cache manifest;
    then the deliberate regressions per seed. -> {'tokens': {run: path}, 'regressions': {...}, 'c7': {run: []}}. Raises RuntimeError on any failure."""
    tokens, c7 = {}, {}
    for r in runs:
        d = f"{dest}/selfcheck/{r['run']}"
        os.makedirs(d, exist_ok=True)
        rc = selfcheck_fn(r, d)
        sp = f"{d}/selfcheck.json"
        if rc != 0 or not os.path.isfile(sp):
            raise RuntimeError(f"selfcheck {r['run']} failed rc {rc}")
        pr = K.c7_check(json.load(open(sp)), rh_sha_of(r["b"]))
        c7[r["run"]] = pr
        if pr:
            raise RuntimeError(f"c7 {r['run']}: {pr}")
        os.makedirs(f"{dest}/tokens", exist_ok=True)
        tp = f"{dest}/tokens/{r['run']}.PASS.json"
        G.mint(r["argv_dict"], sp, tree_shas_now, tp, cache_union=union, arm=r["arm"], others=[caches[o] for o in caches if o != r["arm"]])
        tokens[r["run"]] = tp
    regs = {}
    for b in sorted({r["b"] for r in runs}):
        by_arm = {r["arm"]: r for r in runs if r["b"] == b}
        g = G.deliberate_regressions({a: tokens[x["run"]] for a, x in by_arm.items()}, {a: x["argv_dict"] for a, x in by_arm.items()}, tree_shas_now, caches, union)
        regs.update({f"s{b}:{k}": v for k, v in g.items()})
    if not G.all_red(regs):
        raise RuntimeError(f"a deliberate regression did not fail on the manifest: { {k: v[:2] for k, v in regs.items() if not any(p.startswith('MANIFEST') for p in v)} }")
    return {"tokens": tokens, "regressions": regs, "c7": c7}


def selfcheck_run(r, outdir):
    """CPU selfcheck of one run's argv (the chain's sc_args): --out outdir, --device cpu, --selfcheck-only."""
    a = list(r["argv_dict"]["argv"])
    a[a.index("--out") + 1] = outdir
    a[a.index("--device") + 1] = "cpu"
    e = R.env_for("train"); e.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    log = f"{ADD}/logs/{TAG}_selfcheck_{r['run']}.log"
    with open(log, "w") as fh:
        rc = subprocess.run([R.PY, "-P", f"{TREE}/stack/scripts/v8f_mini_train.py"] + a + ["--selfcheck-only"], env=e, cwd=f"{TREE}/stack/scripts", stdout=fh, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, timeout=4 * 3600).returncode
    return rc if "SELFCHECK PASS" in open(log, errors="replace").read() else (rc or 3)


def rh_sha_of(b, _cache={}):
    if b not in _cache:
        _cache[b] = sha_f(f"{RH_DIR}/RH_s{b}/ckpt_last.pt")
    return _cache[b]


def render_runs():
    runs = []
    for name in K.RUN_ORDER:
        arm, b = name.split("_s")[0], int(name.split("_s")[1])
        d = AV.render(f"{CTL_ARGV}/CTL_s{b}.argv.json", b, CACHE[arm], f"{ADD}/run", arm)
        assert d["run"] == name
        os.makedirs(f"{FULL}/argv", exist_ok=True)
        json.dump(d, open(f"{FULL}/argv/{name}.argv.json", "w"), indent=1)
        runs.append({"run": name, "arm": arm, "b": b, "argv_dict": d})
    return runs


# ------------------------------------------------------------------------------------------------ main
def preflight_dry(plan):
    """A dry selfcheck of INT_s0's argv on the smoke's hybrid INT cache (CPU, background), so a selfcheck / c7 defect shows in the first hours and not after the last block."""
    if os.path.exists(f"{FULL}/preflight.json"):
        return None
    d = AV.render(f"{CTL_ARGV}/CTL_s0.argv.json", 0, SMOKE_INT, f"{FULL}/dry/run", "INT")
    out = f"{FULL}/dry/selfcheck"
    os.makedirs(out, exist_ok=True)
    a = list(d["argv"]); a[a.index("--out") + 1] = out; a[a.index("--device") + 1] = "cpu"
    e = R.env_for("train"); e.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    fh = open(f"{ADD}/logs/{TAG}_dry_selfcheck.log", "w")
    return subprocess.Popen([R.PY, "-P", f"{TREE}/stack/scripts/v8f_mini_train.py"] + a + ["--selfcheck-only"], env=e, cwd=f"{TREE}/stack/scripts", stdout=fh, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL)


def preflight_join(p):
    if p is None:
        return
    rc = p.wait()
    sp = f"{FULL}/dry/selfcheck/selfcheck.json"
    log = open(f"{ADD}/logs/{TAG}_dry_selfcheck.log", errors="replace").read()
    if rc != 0 or "SELFCHECK PASS" not in log or not os.path.isfile(sp):
        stop(f"dry selfcheck of INT_s0 on the smoke cache failed rc {rc}: {log[-300:]!r}")
    pr = K.c7_check(json.load(open(sp)), rh_sha_of(0))
    json.dump({"rc": rc, "c7_problems": pr, "finished": K.stamp()}, open(f"{FULL}/preflight.json", "w"), indent=1)
    if pr:
        stop(f"dry selfcheck c7: {pr}")
    say("preflight: dry selfcheck of INT_s0 on the smoke cache PASS, c7 PASS")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args(argv)
    for d in (FULL, f"{FULL}/blocks", f"{ADD}/logs", f"{ADD}/work/{TAG}", RES):
        os.makedirs(d, exist_ok=True)
    plan = make_plan()
    if a.plan_only:
        print(json.dumps({"blocks": len(plan["blocks"]), "head_clips": len(plan["blocks"][0]["clips"]), "head_extra_build_only": len(plan["blocks"][0]["extra"]),
                          "sizes": [len(b["clips"]) for b in plan["blocks"]][:5] + ["..."], "last": len(plan["blocks"][-1]["clips"]), "smoke": len(plan["smoke"]), "c1b": len(plan["c1b"])}))
        return 0
    if os.path.exists(f"{FULL}/STOP.txt"):
        raise SystemExit(f"{FULL}/STOP.txt exists: read it, fix, delete it and {ADD}/STOP, then relaunch")
    import fcntl
    lk = open(f"{FULL}/driver.lock", "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("another add176_full.py holds the driver lock")
    st = load_state()
    from add176_stage import hf_opener
    plan["opener"] = hf_opener()
    say(f"ADD176 FULL start pid {os.getpid()}: {len(plan['blocks'])} blocks, steps E0->CTLr cache, E1_s0->INT cache, run order {K.RUN_ORDER}")
    n_all = len(plan["all"])
    ok, why = K.disk_gate(shutil_free())
    if not ok:
        stop(why)
    budget_or_stop(st, n_all - sum(v["clips"] for v in st["blocks"].values()), 4, "start")
    dry = preflight_dry(plan)
    for i, b in enumerate(plan["blocks"]):
        if os.path.exists(f"{FULL}/blocks/{b['name']}.done"):
            continue
        if os.path.exists(f"{ADD}/STOP"):
            stop("operator stop file before " + b["name"])
        do_block(b, plan, st)
        if i == 0:
            preflight_join(dry)                                     # the dry selfcheck had a block's time to finish
    preflight_join(dry)
    n_done = len([x for x in os.listdir(f"{FULL}/blocks") if x.endswith(".done")])
    say(f"phase 1 done: {n_done} blocks, GPU realised {st['gpu_s'] / 3600:.2f} h")
    # ---- phase 2
    if not os.path.exists(f"{FULL}/assemble.json"):
        loras = {"INT": LORA, "CTLr": None}
        ledgers = {arm: f"{RES}/encode_ledger_{K.ARMS[arm]['encoder']}_int.jsonl" for arm in K.ARMS}
        asm = assemble_caches(UNION, CACHE, ledgers, loras)
        json.dump(asm, open(f"{FULL}/assemble.json", "w"), indent=1)
        say(f"phase 2: c5 INT {asm['c5']['INT']['PASS']} CTLr {asm['c5']['CTLr']['PASS']} pair {asm['pair']['ok']}")
        if not asm["PASS"]:
            stop(f"c5 FAILED: {json.dumps({k: v for k, v in asm.items() if k != 'finish'})[:400]}")
    # ---- phase 3
    runs = render_runs()
    gp = f"{FULL}/gate.json"
    if not os.path.exists(gp):
        say("phase 3: selfchecks (CPU), c7, gate tokens, deliberate regressions")
        try:
            g = gate_phase(runs, CACHE, selfcheck_run, rh_sha_of, tree_shas(), FULL)
        except RuntimeError as e:
            stop(f"gate: {e}")
        json.dump(g, open(gp, "w"), indent=1)
        say(f"phase 3 PASS: {len(g['tokens'])} tokens, {len(g['regressions'])} deliberate regressions all red on the manifest, c7 clean for {len(g['c7'])} runs")
    g = json.load(open(gp))
    # ---- phase 4
    for i, r in enumerate(runs):
        D = f"{ADD}/run/{r['run']}"
        if os.path.isfile(f"{D}/RUN_RECORD.json"):
            continue
        if os.path.exists(f"{ADD}/STOP"):
            stop("operator stop file before " + r["run"])
        pr = G.verify(g["tokens"][r["run"]], r["argv_dict"], tree_shas(), cache_union=UNION, others=[CACHE[o] for o in CACHE if o != r["arm"]])
        if pr:
            stop(f"gate verify {r['run']}: {pr}")
        budget_or_stop(st, 0, len(runs) - i, r["run"])
        os.makedirs(f"{D}/train", exist_ok=True)
        rc, used, stopped = gpu_train(r["run"], [R.PY, "-P", f"{TREE}/stack/scripts/v8f_mini_train.py"] + r["argv_dict"]["argv"], f"{D}/train.log")
        st["gpu_s"] += used; st["train_gpu_s"] += used; save_state(st)
        if stopped:
            stop(f"operator stop file during {r['run']}")
        ck = f"{D}/train/ckpt_last.pt"
        lg = open(f"{D}/train.log", errors="replace").read()
        if rc != 0 or not os.path.isfile(ck) or "DONE {" not in lg:
            stop(f"run {r['run']} FAILED rc {rc}; tail {lg[-300:]!r}")
        json.dump({"run": r["run"], "ckpt": ck, "ckpt_sha256": sha_f(ck), "argv_sha256": K.argv_sha256(r["argv_dict"]["argv"]), "cache_manifest_sha256": G.manifest_sha(CACHE[r["arm"]]),
                   "gpu_s": round(used), "gpu": "RTX A5000 (pod)", "finished": K.stamp()}, open(f"{D}/RUN_RECORD.json", "w"), indent=1)
        say(f"run {r['run']} done: {used / 60:.0f} GPU-min, ckpt sha256 {sha_f(ck)[:16]}")
    res = {"finished": K.stamp(), "blocks": n_done, "gpu_h": round(st["gpu_s"] / 3600, 3), "train_gpu_h": round(st["train_gpu_s"] / 3600, 3), "c1r": st["c1r"], "c1b": st["c1b"],
           "runs": {r["run"]: json.load(open(f"{ADD}/run/{r['run']}/RUN_RECORD.json")) for r in runs}, "regressions": {k: v[:3] for k, v in g["regressions"].items()}}
    json.dump(res, open(f"{FULL}/FULL_RESULT.json", "w"), indent=1)
    open(f"{FULL}/DONE.txt", "w").write(f"{K.stamp()} {n_done} blocks, 4 runs, GPU {st['gpu_s'] / 3600:.2f} h\n")
    open(R.SHARING, "a").write(f"- {K.stamp()} add176 full stage DONE ({st['gpu_s'] / 3600:.2f} GPU-h realised); no GPU held\n")
    say("ZZ ADD176 FULL ALL DONE ZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
