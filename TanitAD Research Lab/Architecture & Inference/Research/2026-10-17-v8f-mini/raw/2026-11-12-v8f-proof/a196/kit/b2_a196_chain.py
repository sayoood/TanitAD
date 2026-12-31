#!/usr/bin/env python3
"""b2_a196_chain.py -- card ADD196 (SPEEDOVR) on box 2: evaluation only, on six ADD194 checkpoints (DAG, FLATDAG). No training.
Dumps: controls CTRL_DAG_s0 and CTRL_FLATDAG_s0_V0, then DAG s0..2 under V0, GT, CLAMP, V0+CLAMP and FLATDAG s0..2 under CLAMP (all --limit causal). Resumable: a dump with T1_DONE and 141
episode files is skipped. Checkpoint sha256 recorded before the first dump and checked again after the last (c6)."""
import glob, hashlib, json, os, subprocess, sys, time

B2 = "D:/tanitad"
ROOT = B2 + "/a196"
KIT = ROOT + "/kit"
TREE = B2 + "/a193/tree"
PY = B2 + "/venv/Scripts/python.exe"
CACHE_FULL = B2 + "/cache_full"
TRACKS = CACHE_FULL + "/native_tracks.pt"
EVR = TREE + "/TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw"
GRID = EVR + "/eval_grid_windows.json"
JOINE = EVR + "/join_eval141.npz"
RUN = B2 + "/a194/runs"
T1 = ROOT + "/t1"
LOG = ROOT + "/chain.log"
SCRIPT = KIT + "/v8f_t1_eval_ovr.py"
SCRIPT_SHA = "3131b0966c81b932fcb1fc93aee09a54a9f47ecca877b1d519c6e5746d409812"
CARD = KIT + "/PREREG_V8F_PROOF_ADD196.md"
CARD_SHA = "56514e4bed6e0f8bc5bc8b4ea078a30a55058060509dd8207346d78eb127e38d"
ARMS = [f"{a}_s{s}" for s in (0, 1, 2) for a in ("DAG", "FLATDAG")]
BELOW_NORMAL = 0x00004000


def ts():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    line = f"[a196 {ts()}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def stop(step, detail):
    log(f"STOP at {step}: {detail}")
    with open(ROOT + "/STOP.txt", "w", encoding="utf-8") as f:
        f.write(f"{ts()} {step}: {detail}\n")
    sys.exit(2)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def env():
    e = dict(os.environ)
    e.update({"PYTHONPATH": f"{TREE}/stack;{TREE}/taniteval", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
              "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4", "TEMP": B2 + "/tmp", "TMP": B2 + "/tmp",
              "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TREE": TREE})
    e.pop("MSYS_NO_PATHCONV", None)
    return e


def dump(ck, name, opts):
    limit = "causal"
    out, tag = f"{T1}/{name}", f"{name}_m10_{limit}_heads"
    dd = f"{out}/dump_{tag}"
    if os.path.isfile(out + "/T1_DONE") and len(glob.glob(dd + "/ep*.npz")) == 141:
        log(f"[skip] {name}")
        return
    os.makedirs(out + "/ticks", exist_ok=True)
    log(f"T1-kin dump {name} (options {opts or 'none'})")
    t = time.time()
    with open(out + "/t1.log", "ab") as f:
        rc = subprocess.run([PY, SCRIPT, "run", "--ckpt", ck, "--tag", tag, "--tracks", TRACKS, "--eval-cache", CACHE_FULL, "--eval-grid", GRID,
                             "--eval-join", JOINE, "--out-dir", out, "--replan-steps", "10", "--nav", "deadreckon", "--scene", "logged", "--schedule", "periodic",
                             "--limit", limit, "--dump-ticks", out + "/ticks", "--dump-heads", "--device", "cuda"] + opts,
                            stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env(), cwd=B2, creationflags=BELOW_NORMAL).returncode
    if rc != 0:
        stop(name, f"v8f_t1_eval_ovr.py rc={rc}")
    n = len(glob.glob(dd + "/ep*.npz"))
    if n != 141 or not os.path.isfile(f"{out}/t1v8f_{tag}.json"):
        stop(name, f"{n} ep files / result json missing")
    open(out + "/T1_DONE", "w").write(ts() + "\n")
    log(f"DUMP DONE {name} ({time.time() - t:.0f} s)")


def main():
    os.makedirs(T1, exist_ok=True)
    if sha(CARD) != CARD_SHA:
        stop("preflight", "card sha256 differs")
    if sha(SCRIPT) != SCRIPT_SHA:
        stop("preflight", "v8f_t1_eval_ovr.py sha256 differs")
    cks = {a: f"{RUN}/{a}/ckpt_last.pt" for a in ARMS}
    rec = ROOT + "/ck_sha_before.json"
    if not os.path.isfile(rec):
        json.dump({a: sha(p) for a, p in cks.items()}, open(rec, "w"), indent=1)
        log("checkpoint sha256 recorded (c6)")
    log("preflight PASS")
    V0, GT, CL = ["--t-speed-override", "v0"], ["--t-speed-override", "gt"], ["--o-speed-feat-clamp", "19.4"]
    dump(cks["DAG_s0"], "CTRL_DAG_s0", [])
    dump(cks["FLATDAG_s0"], "CTRL_FLATDAG_s0_V0", V0)
    for s in (0, 1, 2):
        dump(cks[f"DAG_s{s}"], f"DAG_s{s}_V0", V0)
    for s in (0, 1, 2):
        dump(cks[f"DAG_s{s}"], f"DAG_s{s}_CLAMP", CL)
        dump(cks[f"FLATDAG_s{s}"], f"FLATDAG_s{s}_CLAMP", CL)
    for s in (0, 1, 2):
        dump(cks[f"DAG_s{s}"], f"DAG_s{s}_V0CLAMP", V0 + CL)
    for s in (0, 1, 2):
        dump(cks[f"DAG_s{s}"], f"DAG_s{s}_GT", GT)
    after = {a: sha(p) for a, p in cks.items()}
    ok = after == json.load(open(rec))
    json.dump({"c4_checkpoints_unchanged": ok, "after": after}, open(ROOT + "/ck_sha_after.json", "w"), indent=1)
    if not ok:
        stop("c4", "a checkpoint sha256 changed")
    open(ROOT + "/A196_CHAIN.DONE", "w").write(ts() + "\n")
    log("CHAIN DONE")


if __name__ == "__main__":
    main()
