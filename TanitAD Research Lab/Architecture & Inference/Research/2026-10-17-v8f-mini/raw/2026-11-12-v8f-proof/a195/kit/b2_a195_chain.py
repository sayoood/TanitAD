#!/usr/bin/env python3
"""b2_a195_chain.py -- card ADD195 (LIMITCAP) on box 2: evaluation only, on the twelve ADD194 checkpoints. No training.
Dumps: CTRL_DAG_s0 (causal, the copy; control c1), DAG/FLATDAG s0..2 under causal_cap2, then under off. Resumable: a dump with T1_DONE and 141
episode files is skipped. Checkpoint sha256 recorded before the first dump and checked again after the last (c4)."""
import glob, hashlib, json, os, subprocess, sys, time

B2 = "D:/tanitad"
ROOT = B2 + "/a195"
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
SCRIPT = KIT + "/v8f_t1_eval_cap.py"
SCRIPT_SHA = "ee40168b872b22401272b19c0f0142771c0e4adb8ad1cb9750b1a08226ba301a"
CARD = KIT + "/PREREG_V8F_PROOF_ADD195.md"
CARD_SHA = "55621888dc927693d31660d983fcea41d241563f7435796492dd42106282555c"
ARMS = [f"{a}_s{s}" for s in (0, 1, 2) for a in ("DAG", "FLATDAG")]
BELOW_NORMAL = 0x00004000


def ts():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    line = f"[a195 {ts()}] {msg}"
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


def dump(ck, name, limit):
    out, tag = f"{T1}/{name}", f"{name}_m10_{limit}_heads"
    dd = f"{out}/dump_{tag}"
    if os.path.isfile(out + "/T1_DONE") and len(glob.glob(dd + "/ep*.npz")) == 141:
        log(f"[skip] {name}")
        return
    os.makedirs(out + "/ticks", exist_ok=True)
    log(f"T1-kin dump {name} (--limit {limit})")
    t = time.time()
    with open(out + "/t1.log", "ab") as f:
        rc = subprocess.run([PY, SCRIPT, "run", "--ckpt", ck, "--tag", tag, "--tracks", TRACKS, "--eval-cache", CACHE_FULL, "--eval-grid", GRID,
                             "--eval-join", JOINE, "--out-dir", out, "--replan-steps", "10", "--nav", "deadreckon", "--scene", "logged", "--schedule", "periodic",
                             "--limit", limit, "--dump-ticks", out + "/ticks", "--dump-heads", "--device", "cuda"],
                            stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env(), cwd=B2, creationflags=BELOW_NORMAL).returncode
    if rc != 0:
        stop(name, f"v8f_t1_eval_cap.py rc={rc}")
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
        stop("preflight", "v8f_t1_eval_cap.py sha256 differs")
    cks = {a: f"{RUN}/{a}/ckpt_last.pt" for a in ARMS}
    rec = ROOT + "/ck_sha_before.json"
    if not os.path.isfile(rec):
        json.dump({a: sha(p) for a, p in cks.items()}, open(rec, "w"), indent=1)
        log("checkpoint sha256 recorded (c4)")
    log("preflight PASS")
    dump(cks["DAG_s0"], "CTRL_DAG_s0", "causal")
    for a in ARMS:
        dump(cks[a], f"{a}_cap2", "causal_cap2")
    for a in ARMS:
        dump(cks[a], f"{a}_off", "off")
    after = {a: sha(p) for a, p in cks.items()}
    ok = after == json.load(open(rec))
    json.dump({"c4_checkpoints_unchanged": ok, "after": after}, open(ROOT + "/ck_sha_after.json", "w"), indent=1)
    if not ok:
        stop("c4", "a checkpoint sha256 changed")
    open(ROOT + "/A195_CHAIN.DONE", "w").write(ts() + "\n")
    log("CHAIN DONE")


if __name__ == "__main__":
    main()
