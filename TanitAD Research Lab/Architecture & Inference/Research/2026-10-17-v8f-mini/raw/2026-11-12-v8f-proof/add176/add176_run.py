#!/usr/bin/env python3
"""add176_run.py -- card ADD176: the resumable pod pipeline. Per block of <= 300 clips:
   stage (range-read the camera of the NVIDIA corpus; 1 process, 4 threads)  ->  build v2ep (production builder, 2 worker processes, nice)  ->  encode (GPU, under the flock)
   ->  write INT clips (mode int)  ->  delete the block's camera, egomotion and frames (literal paths, logged)  ->  done-marker.
A block with a done-marker is skipped. A stop file ends the run after the block in hand. PRIORITY_refcv9 makes the encode step yield (exit 75 after the clip in hand) and wait.
GPU only under ``flock /workspace/locks/gpu.lock`` (taken here, per encode step; CPU steps run outside it so another session's block is never blocked by a CPU phase).

  python add176_run.py --tag smoke --clips-file smoke_clips.txt --steps E0:c1,E1_s0:int --int-cache <dir> [--block-size 300]
  steps: comma list of  <encoder>:<mode>  (encoder E0 = no LoRA; any other = <enc-dir>/<encoder>/lora_head_<encoder>.pt); each is run on every block before the block is deleted.
Markers (under <ADD>/done/<tag>/): block_NNNN.done (json), ALL.done, STOP.txt (first failure). Stop request: touch <ADD>/STOP. No address, port or pod id in this file.
"""
import argparse, json, os, shutil, subprocess, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import add176_core as K

ADD = "/workspace/v8proof/add176"
PY = "/workspace/v8proof/venv/bin/python"
LOCK = "/workspace/locks/gpu.lock"
PRIO = "/workspace/locks/PRIORITY_refcv9"
SHARING = "/workspace/SHARING.md"
UNION = "/workspace/v8proof/cache_union"
DELETIONS = "/workspace/v8proof/DELETIONS.log"


def say(tag, m):
    line = f"{K.stamp()} {m}"
    print(line, flush=True)
    open(f"{ADD}/logs/{tag}.log", "a").write(line + "\n")


def dir_size(p):
    t = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try:
                t += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return t


def delete_block(tag, root):
    """Delete the block folder (stage + v2ep) by literal absolute path; it must lie under <ADD>/work/<tag>/. Logged (path, size)."""
    base = f"{ADD}/work/{tag}/"
    assert os.path.isabs(root) and root.startswith(base) and root != base and ".." not in root, f"refusing to delete {root}"
    if not os.path.isdir(root):
        return 0
    size = dir_size(root)
    shutil.rmtree(root)
    open(DELETIONS, "a").write(f"{K.stamp()}\t{root}\t{size} B\tadd176 block scratch (camera + egomotion + v2ep frames; re-creatable by the same command from the published corpus)\n")
    return size


def env_for(kind):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_XET="1")
    lib = f"{ADD}/pylibs"
    if kind == "train":
        tree = "/workspace/v8proof/tree_b2"
        e.update(PYTHONPATH=":".join([tree + "/stack", tree + "/stack/scripts", tree]), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        e.pop("CUDA_VISIBLE_DEVICES", None)
        return e
    if kind == "build":
        e.update(PYTHONPATH=lib, TANITAD_STACK="/workspace/v8proof/tree_b2/stack", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    else:
        e.update(PYTHONPATH=lib, ADD176_ENCDIST=f"{ADD}/code/encdist", HF_HOME=f"{ADD}/hf", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        e.pop("CUDA_VISIBLE_DEVICES", None)
    return e


def compute_apps():
    o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return [x.strip() for x in o.splitlines() if x.strip()]


def gpu_step(tag, name, args, log, stop_file, kind="enc", cwd=None, timeout=None):
    """Wait for PRIORITY_refcv9 to be absent, take the flock, run ``args`` (exit 75 = yielded: release and loop). Returns (rc, gpu_seconds_held)."""
    import fcntl                                                  # POSIX only (the pod); the tests never reach here
    held = 0.0
    while True:
        while os.path.exists(PRIO) and not os.path.exists(stop_file):
            say(tag, f"{name}: PRIORITY_refcv9 present, waiting"); time.sleep(60)
        if os.path.exists(stop_file):
            return 75, held
        fd = open(LOCK, "a")
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            if os.path.exists(PRIO):
                continue
            apps = compute_apps()
            if apps:
                say(tag, f"{name}: lock held but nvidia-smi shows compute apps {apps}; waiting"); time.sleep(120); continue
            t0 = time.time()
            open(SHARING, "a").write(f"- {K.stamp()} add176 (v8proof ADD176 build agent): GPU start {name} under the flock; yields to PRIORITY_refcv9 after the clip in hand\n")
            with open(log, "a") as fh:
                try:
                    rc = subprocess.run(args, env=env_for(kind), cwd=cwd or ADD, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
            dt = time.time() - t0; held += dt
            open(SHARING, "a").write(f"- {K.stamp()} add176: GPU end {name} rc {rc}, realised {dt:.0f} s, flock released\n")
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN); fd.close()
        if rc == 75:
            say(tag, f"{name}: yielded (PRIORITY or stop); resuming after it clears"); continue
        return rc, held


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--clips-file", required=True); ap.add_argument("--steps", required=True)
    ap.add_argument("--int-cache", default=None); ap.add_argument("--block-size", type=int, default=K.BLOCK)
    ap.add_argument("--stage-threads", type=int, default=4); ap.add_argument("--build-workers", type=int, default=2)
    ap.add_argument("--manifest", default=f"{UNION}/train/manifest.jsonl"); ap.add_argument("--max-blocks", type=int, default=0)
    a = ap.parse_args(argv)
    tag = a.tag
    done_dir, stop_file = f"{ADD}/done/{tag}", f"{ADD}/STOP"
    for d in (done_dir, f"{ADD}/logs", f"{ADD}/work/{tag}", f"{ADD}/res/{tag}"):
        os.makedirs(d, exist_ok=True)
    steps = [s.split(":") for s in a.steps.split(",")]
    for enc, mode in steps:
        if mode == "int" and not a.int_cache:
            raise SystemExit("mode int needs --int-cache")
    import pandas as pd
    import add176_stage as S
    ci = pd.read_parquet(f"{ADD}/meta/clip_index.parquet")
    chunk_of = {c: int(ci.loc[c, "chunk"]) for c in dict.fromkeys(x.strip() for x in open(a.clips_file) if x.strip())}
    clips = list(chunk_of)
    miss = [c for c in clips if c not in ci.index]
    if miss:
        raise SystemExit(f"{len(miss)} clips are not in NVIDIA clip_index.parquet")
    blocks = K.plan_blocks(clips, a.block_size, key=lambda c: chunk_of[c])
    say(tag, f"{len(clips)} clips in {len(blocks)} blocks of <= {a.block_size}; steps {steps}")
    opener = S.hf_opener()
    nb = 0
    for i, blk in enumerate(blocks):
        name = K.block_name(i)
        if os.path.exists(f"{done_dir}/{name}.done"):
            continue
        if os.path.exists(stop_file):
            say(tag, f"stop file present: ending before {name}"); return 0
        if a.max_blocks and nb >= a.max_blocks:
            break
        root = f"{ADD}/work/{tag}/{name}"
        stage_root, v2ep = f"{root}/stage", f"{root}/v2ep"
        os.makedirs(v2ep, exist_ok=True)
        rec = {"block": name, "n_clips": len(blk), "started": K.stamp()}
        def stop(why):
            say(tag, f"STOP {name}: {why}")
            open(f"{done_dir}/STOP.txt", "w").write(f"{K.stamp()} {name} {why}\n")
            return 1
        rows, wall, nbytes, nok = S.stage_block(blk, chunk_of, stage_root, opener, a.stage_threads, f"{ADD}/res/{tag}/stage_ledger.jsonl")
        ok = [r["clip"] for r in rows if r.get("status") == "OK"]
        rec["stage"] = {"ok": nok, "fail": [r for r in rows if r.get("status") != "OK"][:5], "wall_s": round(wall, 1), "bytes": nbytes, "MB_per_s": round(nbytes / 1e6 / max(wall, 1e-9), 2),
                        "mp4_MB_mean": round(sum(r.get("mp4_bytes", 0) for r in rows) / max(len(ok), 1) / 1e6, 2)}
        say(tag, f"{name}: staged {nok}/{len(blk)} in {wall:.0f}s ({rec['stage']['MB_per_s']} MB/s)")
        if nok != len(blk):
            return stop(f"stage: {len(blk) - nok} clips failed")
        cf = f"{root}/clips.txt"
        open(cf, "w").write("\n".join(ok) + "\n")
        t0 = time.time()
        r = subprocess.run([PY, f"{ADD}/code/add176_build.py", "--root", stage_root, "--clips", cf, "--out", v2ep, "--ledger", f"{ADD}/res/{tag}/build_ledger.jsonl", "--workers", str(a.build_workers)],
                           env=env_for("build"), cwd=ADD, stdout=open(f"{ADD}/logs/{tag}_build.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        rec["build"] = {"rc": r.returncode, "wall_s": round(time.time() - t0, 1), "clips_per_h": round(len(ok) / max(time.time() - t0, 1e-9) * 3600, 1),
                        "v2ep_MB_mean": round(dir_size(v2ep) / 1e6 / max(len(ok), 1), 2)}
        say(tag, f"{name}: built rc {r.returncode} in {rec['build']['wall_s']}s ({rec['build']['clips_per_h']} clips/h, {rec['build']['v2ep_MB_mean']} MB/clip)")
        if r.returncode != 0:
            return stop("build failed")
        rec["encode"] = {}
        for enc, mode in steps:
            lora = None if enc == "E0" else f"{ADD}/enc/encdist/{enc}/lora_head_{enc}.pt"
            res = f"{ADD}/res/{tag}/{name}_{enc}_{mode}.json"
            args = [PY, f"{ADD}/code/add176_encode.py", "--clips", cf, "--v2ep", v2ep, "--cache-union", f"{UNION}/train/clips", "--manifest", a.manifest, "--encoder", enc, "--mode", mode,
                    "--ledger", f"{ADD}/res/{tag}/encode_ledger_{enc}_{mode}.jsonl", "--result", res, "--stop", stop_file]
            if lora:
                args += ["--lora", lora]
            if mode == "int":
                args += ["--int-cache", a.int_cache]
            rc, held = gpu_step(tag, f"{tag}/{name}/{enc}:{mode}", args, f"{ADD}/logs/{tag}_encode.log", stop_file)
            if rc == 75:
                say(tag, "stop file: ending"); return 0
            if rc != 0:
                return stop(f"encode {enc}:{mode} rc {rc}")
            j = json.load(open(res))
            rec["encode"][f"{enc}:{mode}"] = {"gpu_held_s": round(held, 1), "encode_s": j["encode_s"], "frames": j["frames"], "fps": j["fps"], "c1_by_part": j["c1_by_part"]}
            say(tag, f"{name}: {enc}:{mode} {j['frames']} frames, {j['fps']} frames/s, held {held:.0f}s")
        rec["deleted_bytes"] = delete_block(tag, root)
        rec["finished"] = K.stamp()
        json.dump(rec, open(f"{done_dir}/{name}.done", "w"), indent=1)
        nb += 1
    if all(os.path.exists(f"{done_dir}/{K.block_name(i)}.done") for i in range(len(blocks))):
        json.dump({"finished": K.stamp(), "blocks": len(blocks)}, open(f"{done_dir}/ALL.done", "w"))
        say(tag, "ZZ ADD176 RUN ALL DONE ZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
