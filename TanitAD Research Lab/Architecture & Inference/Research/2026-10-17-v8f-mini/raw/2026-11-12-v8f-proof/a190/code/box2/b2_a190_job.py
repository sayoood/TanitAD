#!/usr/bin/env python3
"""b2_a190_job.py -- card ADD190, ON BOX 2 (started by D:/tanitad/launch.ps1 from jobs/a190*.cmd, which maps F: to D:/tanitad/rd188/F for this logon session):
ONE job: preflight -> GPU part (E0 route control, E1_s0 re-encode of read set P) -> CPU part (states of INT_s0/INT_s1/CTLr_s0/CTLr_s1 at the read rows, the read) -> RESULT_A190.json.

  --root DIR      run folder (default D:/tanitad/a190/run); out/ holds P_LIST.txt, tokens, states, the result
  --rehearse      4 real clips, bootstrap cut, every INT number redacted (finite flags only); root D:/tanitad/a190/rehearse
  --phase all|power   power = list, time check, CTLr states, control 1 + planted power control + permuted labels on CTLr only (no GPU, no INT state)
  --preflight     read only, rc 0 / 3

Resume markers <root>/state/<step>.done. Stop lines: P under 150 clips, D: free under 1.5 GiB, GPU encode above 1 GPU-h (3,600 s cumulative), a foreign box-2 busy file, GPU above 3,000 MiB in use.
Ends with the line `ZZ A190 END OK|FAIL`; writes <root>/A190.DONE (sha256 of RESULT_A190.json) or <root>/STOP.txt. No address, port or host id in this file."""
import argparse, hashlib, json, os, shutil, subprocess, sys, threading, time
B2 = os.environ.get("A190_B2", "D:/tanitad")
CODE = B2 + "/a190/code"
PY = B2 + "/venv/Scripts/python.exe"
RD = B2 + "/rd188"
LORA = B2 + "/encdist/run/E1_s0/lora_head_E1_s0.pt"
LORA_SHA = "a13d99db565b4fd19ee6b7f585296c5b6031da2e5f3dd529c48da30e4122df42"
BUSY = B2 + "/rhacc10k/BOX2_BUSY.txt"
OWNER = "A190"
MIN_FREE_GIB = 1.5
GPU_IDLE_MIB = int(os.environ.get("B2_GPU_IDLE_MIB", "3000"))
CK = {"INT_s0": ("rd188/exports", "adf9543df93c9629bedf89f99d1104593ee946d5cbaa65d9a0b26ac3ab573111"), "INT_s1": ("rd188/exports", "9cc109ff3d14b09b4d46f88ce5690bf1eb16ae95aa400dfd009c0e4bdab42d35"),
      "CTLr_s0": ("a190/exports", "9db0026b45e6d1afd2d20f31784ba6fb33d3c12846a742d0233f526860000e75"), "CTLr_s1": ("a190/exports", "dae22d0f2eb20e3dd7b5ecabd4014b6a5e2c62e36a4ae32982a45efef992c83b")}
LOCK = threading.Lock(); FAIL = []
ts = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(*a):
    with LOCK:
        print(ts(), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def free_gib():
    return shutil.disk_usage(B2[:3]).free / 2 ** 30


def gpu_used_mib():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8", timeout=30).stdout
        return max(int(x) for x in o.split())
    except Exception:                                              # noqa: BLE001
        return None


def problems(root, gpu):
    p = []
    if os.path.exists(root + "/STOP.txt"):
        p.append("STOP.txt present")
    need = [PY, CODE + "/reader_a190.py", CODE + "/a190_reencode.py", RD + "/sk/sklearn/__init__.py", RD + "/WUA_LABELS.npz", "F:/TanitAD-scratch/v8proof/wua/wua_a1.py",
            "F:/TanitAD-scratch/v8proof/a185/b2port/tree_a184/stack/tanitad/models/v8f_mini.py", B2 + "/encdist/work/ROWS2_MID.npz", B2 + "/encdist/work/LAB2_MID.npz",
            B2 + "/encdist/run/preds4/E0.npz", B2 + "/encdist/run/preds4/E1_s0.npz", B2 + "/cache_union/train/manifest.jsonl", B2 + "/encdist/code/encdist_core.py", B2 + "/encdist/code/encdist_reencode4.py"]
    p += ["missing " + f for f in need if not os.path.isfile(f)]
    for arm, (d, sh) in CK.items():
        f = f"{B2}/{d[:d.index('/')]}/{d[d.index('/') + 1:]}/{arm}/ckpt_cfgstripped.pt"
        if not os.path.isfile(f):
            p.append("missing " + f)
        elif sha256(f) != sh:
            p.append(f"{arm} checkpoint sha256 differs from the pin")
    if gpu:
        if not os.path.isfile(LORA):
            p.append("LoRA file missing")
        elif sha256(LORA) != LORA_SHA:
            p.append("LoRA sha256 differs from the pin")
    fg = free_gib()
    if fg < MIN_FREE_GIB:
        p.append(f"D: free {fg:.2f} GiB < {MIN_FREE_GIB}")
    if os.path.exists(BUSY) and OWNER not in open(BUSY, encoding="utf-8", errors="replace").read():
        p.append("box-2 busy file held by another owner")
    if gpu:
        g = gpu_used_mib()
        if g is None:
            p.append("GPU memory not readable")
        elif g > GPU_IDLE_MIB:
            p.append(f"GPU holds {g} MiB > {GPU_IDLE_MIB}")
    return p


def cpu_env(root, rehearse):
    e = dict(os.environ, A190_OUT=root + "/out", A190_WUA="F:/TanitAD-scratch/v8proof/wua", A190_TREE="F:/TanitAD-scratch/v8proof/a185/b2port/tree_a184/stack", A190_SK=RD + "/sk",
             A190_LAB=RD + "/WUA_LABELS.npz", A190_EXP_INT=RD + "/exports", A190_EXP_CTL=B2 + "/a190/exports", A190_THREADS="4", CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    if rehearse:
        e.update(A190_PMIN="4", A190_MAXP="4")
    e.pop("PYTHONPATH", None)
    return e


def step(root, name, cmd, must, env=None, okrc=(0,)):
    m = f"{root}/state/{name}.done"
    if os.path.exists(m) and os.path.exists(must):
        return True
    fg = free_gib()
    if fg < MIN_FREE_GIB:
        rc = f"D: free {fg:.2f} GiB < {MIN_FREE_GIB}"
    else:
        log("RUN", name); t = time.time()
        with open(f"{root}/logs/{name}.log", "ab") as lf:
            rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, creationflags=0x08000000)
        log("RC", name, rc, f"{time.time() - t:.0f}s")
    if rc not in okrc or not os.path.exists(must):
        open(f"{root}/STOP.txt", "a").write(f"{ts()} {name} rc {rc} file {os.path.exists(must)}\n"); FAIL.append(name); return False
    json.dump({"rc": rc, "file": must, "sha256": sha256(must), "ts": ts()}, open(m, "w"), indent=1)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root"); ap.add_argument("--rehearse", action="store_true"); ap.add_argument("--phase", default="all", choices=("all", "power")); ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args(argv)
    root = (a.root or (B2 + ("/a190/rehearse" if a.rehearse else "/a190/run"))).replace("\\", "/")
    gpu = a.phase == "all"
    pr = problems(root, gpu)
    if a.preflight:
        print(json.dumps({"problems": pr, "root": root, "min_free_gib": MIN_FREE_GIB, "free_gib": round(free_gib(), 2)})); return 0 if not pr else 3
    for d in ("state", "logs", "out"):
        os.makedirs(f"{root}/{d}", exist_ok=True)
    if pr:
        open(root + "/STOP.txt", "w").write("; ".join(pr) + "\n"); log("STOP", pr); print("ZZ A190 END FAIL preflight", flush=True); return 3
    try:
        fd = os.open(BUSY, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{OWNER} {a.phase} since {ts()}\n".encode()); os.close(fd)
    except FileExistsError:
        open(root + "/STOP.txt", "w").write("box-2 busy file exists\n"); print("ZZ A190 END FAIL busy", flush=True); return 3
    try:
        out = root + "/out"; env = cpu_env(root, a.rehearse); R = [PY, "-I", "-B", CODE + "/reader_a190.py"]
        boot = ["--boot", "50"] if a.rehearse else []
        ok = step(root, "plist", R + ["--plist"], out + "/P_LIST.txt", env)
        ok = ok and step(root, "time_check", R + ["--time-check"], out + "/TIME_CHECK_A190.json", env)
        if ok and gpu:
            tok = root + "/tokens_E1_s0"
            ok = step(root, "gpu", [PY, "-I", "-B", CODE + "/a190_reencode.py", "--plist", out + "/P_LIST.txt", "--lora", LORA, "--lora-sha256", LORA_SHA, "--out", tok, "--route-out", out + "/E0_ROUTE_A190.json",
                                    "--budget", root + "/state/gpu_budget.json"], tok + "/A190_E1_TOKENS.json", dict(os.environ))
        if ok:
            lanes = [[("CTLr_s0", None), ("INT_s0", 1)], [("CTLr_s1", None), ("INT_s1", 1)]] if gpu else [[("CTLr_s0", None)], [("CTLr_s1", None)]]

            def lane(items):
                for arm, needs_tok in items:
                    cmd = R + ["--extract", arm] + (["--tokens-dir", root + "/tokens_E1_s0"] if needs_tok else [])
                    if not step(root, "extract_" + arm, cmd, f"{out}/STATES_{arm}.npz", env):
                        return
            th = [threading.Thread(target=lane, args=(x,)) for x in lanes]; [t.start() for t in th]; [t.join() for t in th]
            ok = not FAIL
        if ok:
            ok = step(root, "power_ctlr", R + ["--power-ctlr"] + boot, out + "/POWER_CTLR_A190.json", env)
        if ok and gpu:
            ok = step(root, "read", R + ["--read"] + boot + (["--redact"] if a.rehearse else []), out + "/RESULT_A190.json", env)
        if ok:
            fin = out + ("/RESULT_A190.json" if gpu else "/POWER_CTLR_A190.json")
            open(root + "/A190.DONE", "w").write(sha256(fin) + "\n")
        log("ZZ A190 END", "OK" if ok else "FAIL " + ",".join(FAIL))
        print("ZZ A190 END", "OK" if ok else "FAIL", flush=True)
        return 0 if ok else 1
    finally:
        try:
            if OWNER in open(BUSY, encoding="utf-8", errors="replace").read():
                os.remove(BUSY)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
