#!/usr/bin/env python3
"""b2_a189_job.py -- card ADD189, ON BOX 2 (started by D:/tanitad/launch.ps1 from jobs/a189_reencode.cmd): ONE job, the eval-141 re-encode with E1_s0 -> D:/tanitad/a189/out/eval_E1_s0.
Refuses (STOP.txt, rc 3) when: the LoRA file's sha256 differs from the pin, D: has less than MIN_FREE_GIB free, another owner holds the box-2 busy file, the GPU already holds more than GPU_IDLE_MIB,
the source cache / v2ep frames are not 141 clips, or a STOP.txt exists. Takes the box-2 busy file with O_EXCL for the run and removes it at the end (only if it is its own). On success writes
A189_REENCODE.DONE (the sha256 of A189_E1_TOKENS.json). Resumable: a rerun skips clips whose file already loads. Modes: --preflight (read only, rc 0 / 3), --dry (prints the plan, runs nothing).
No address, port or host id in this file."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
B2 = os.environ.get("A189_B2", "D:/tanitad")
ROOT = B2 + "/a189"
CODE = ROOT + "/code"
OUTD = ROOT + "/out/eval_E1_s0"
LORA = B2 + "/encdist/run/E1_s0/lora_head_E1_s0.pt"
LORA_SHA = "a13d99db565b4fd19ee6b7f585296c5b6031da2e5f3dd529c48da30e4122df42"
V2EP = B2 + "/data/eval141-256rb"
SRC = B2 + "/cache"
PY = B2 + "/venv/Scripts/python.exe"
BUSY = B2 + "/rhacc10k/BOX2_BUSY.txt"
OWNER = "A189"
MIN_FREE_GIB = 1.6                 # output about 0.6 GiB (141 x 4.1 MB) plus the .part file; box 2 D: held 4.4 GiB when this was written
GPU_IDLE_MIB = int(os.environ.get("B2_GPU_IDLE_MIB", "3000"))
N = 141


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def free_gib(p):
    return shutil.disk_usage(p).free / 2 ** 30


def gpu_used_mib():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8", timeout=30).stdout
        return max(int(x) for x in o.split())
    except Exception:                                              # noqa: BLE001
        return None


def problems(check_gpu=True, root=ROOT):
    p = []
    if os.path.exists(root + "/STOP.txt"):
        p.append("STOP.txt present")
    if not os.path.isfile(LORA):
        p.append("LoRA file missing")
    elif sha256(LORA) != LORA_SHA:
        p.append("LoRA sha256 differs from the pin")
    for d, what in ((SRC + "/eval/clips", "source cache clips"), (V2EP, "v2ep frames")):
        if not os.path.isdir(d):
            p.append(what + " missing")
        else:
            n = len([x for x in os.listdir(d) if x.endswith(".pt")])
            if n != N:
                p.append(f"{what}: {n} files, expected {N}")
    for f in (PY, CODE + "/a189_eval_reencode.py", B2 + "/encdist/code/encdist_core.py", B2 + "/encdist/code/encdist_reencode4.py"):
        if not os.path.isfile(f):
            p.append("missing " + f)
    fg = free_gib(B2[:3])
    if fg < MIN_FREE_GIB:
        p.append(f"D: free {fg:.2f} GiB < {MIN_FREE_GIB}")
    if os.path.exists(BUSY) and OWNER not in open(BUSY, encoding="utf-8", errors="replace").read():
        p.append("box-2 busy file held by another owner")
    if check_gpu:
        g = gpu_used_mib()
        if g is None:
            p.append("GPU memory not readable")
        elif g > GPU_IDLE_MIB:
            p.append(f"GPU holds {g} MiB > {GPU_IDLE_MIB}")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--preflight", action="store_true"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--max-clips", type=int, default=0)
    a = ap.parse_args(argv)
    pr = problems()
    if a.preflight or a.dry:
        print(json.dumps({"problems": pr, "out": OUTD, "min_free_gib": MIN_FREE_GIB}))
        return 0 if not pr else 3
    os.makedirs(ROOT + "/out", exist_ok=True)
    if pr:
        open(ROOT + "/STOP.txt", "w", encoding="utf-8").write("; ".join(pr) + "\n"); print("STOP", pr); return 3
    try:
        fd = os.open(BUSY, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        open(ROOT + "/STOP.txt", "w", encoding="utf-8").write("box-2 busy file exists\n"); return 3
    os.write(fd, f"{OWNER} eval-141 re-encode since {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n".encode()); os.close(fd)
    try:
        cmd = [PY, "-I", CODE + "/a189_eval_reencode.py", "--lora", LORA, "--lora-sha256", LORA_SHA, "--out", OUTD]
        if a.max_clips:
            cmd += ["--max-clips", str(a.max_clips)]
        rc = subprocess.run(cmd).returncode
        idf = OUTD + "/A189_E1_TOKENS.json"
        if rc != 0 or not os.path.isfile(idf):
            open(ROOT + "/STOP.txt", "w", encoding="utf-8").write(f"re-encode rc {rc}\n"); return 3
        open(ROOT + "/A189_REENCODE.DONE", "w", encoding="utf-8").write(sha256(idf) + "\n")
        return 0
    finally:
        try:
            if OWNER in open(BUSY, encoding="utf-8", errors="replace").read():
                os.remove(BUSY)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
