#!/usr/bin/env python3
"""b2_a191_job.py -- card ADD191 (WMHEAD), ON BOX 2 (started by D:/tanitad/launch.ps1 from jobs/a191*.cmd). CPU only, no GPU, no lock. ONE job:
preflight -> self-test (no future frame, logged track -> logged act) -> feature dump of the four checkpoints (two lanes of 4 threads) -> control 1 -> planted blocks on F0 (oracle, detection limit) -> read -> RESULT_A191.json.

  --root DIR      run folder (default D:/tanitad/a191/run): feat/ (FEAT_<arm>.npz), out/ (JSON), logs/, state/ (resume markers)
  --rehearse      every 14th clip (about 10 clips), B 100, 6 permutations, the card's E and I numbers redacted to finite flags; root D:/tanitad/a191/rehearse
  --phase all|detect   detect = F0-only dumps of the two bases and the planted-block read (oracle + detection limit); root D:/tanitad/a191/detect
  --preflight     read only, rc 0 / 3

Stop lines: D: free under 1.5 GiB, a missing input, a checkpoint sha256 off its pin, STOP.txt. The job is restartable: a step with a marker and its file is skipped.
Ends with the line `ZZ A191 END OK|FAIL`; writes <root>/A191.DONE (sha256 of the final JSON) or <root>/STOP.txt. No address, port or host id in this file."""
import argparse, hashlib, json, os, shutil, subprocess, sys, threading, time
B2 = os.environ.get("A191_B2", "D:/tanitad")
CODE = B2 + "/a191/code"
PY = B2 + "/venv/Scripts/python.exe"
MIN_FREE_GIB = 1.5
LOCK = threading.Lock(); FAIL = []
ARMS = ("RH_s0", "RH_s1", "C0R1Bb_s0", "C0R0Bb_s0")
CKS = {"RH_s0": (B2 + "/rhacc10k/inputs/RH_s0/ckpt_last.pt", "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5"),
       "RH_s1": (B2 + "/rhacc10k/inputs/RH_s1/ckpt_last.pt", "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9"),
       "C0R1Bb_s0": (B2 + "/a188/run_a188/runs/C0R1Bb_s0/train/ckpt_last.pt", "3ffeb7ceb99bc4e776aba6913e969727b724ff46fee0e113f04803976a3e5d6b"),
       "C0R0Bb_s0": (B2 + "/a185b2/run_a185b2/runs/C0R0Bb_s0/train/ckpt_last.pt", "191d85e2656234b9d6566d4e7460b079955ebd567ec9a2f5dff15ec106c55e01")}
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


def problems(root, arms):
    p = []
    if os.path.exists(root + "/STOP.txt"):
        p.append("STOP.txt present")
    need = [PY, CODE + "/reader_a191.py", CODE + "/dump_a191.py", CODE + "/feat_a191.py", CODE + "/BANKED_PLANS_A191.npz", B2 + "/rhacc10k/tree/stack/scripts/v8f_t1_eval.py",
            B2 + "/rhacc10k/pins/eval_grid_windows.json", B2 + "/rhacc10k/pins/join_eval141.npz", B2 + "/cache/native_tracks.pt", B2 + "/cache/eval/manifest.jsonl"]
    p += ["missing " + f for f in need if not os.path.isfile(f)]
    for a in arms:
        f, want = CKS[a]
        if not os.path.isfile(f):
            p.append("missing " + f)
        elif sha256(f) != want:
            p.append(f"{a} checkpoint sha256 differs from the pin")
    fg = free_gib()
    if fg < MIN_FREE_GIB:
        p.append(f"D: free {fg:.2f} GiB < {MIN_FREE_GIB}")
    return p


def step(root, name, cmd, must, env, okrc=(0,)):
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
    ap.add_argument("--root"); ap.add_argument("--rehearse", action="store_true"); ap.add_argument("--phase", default="all", choices=("all", "detect")); ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args(argv)
    root = (a.root or (B2 + ("/a191/rehearse" if a.rehearse else "/a191/detect" if a.phase == "detect" else "/a191/run"))).replace("\\", "/")
    arms = ARMS[:2] if a.phase == "detect" else ARMS
    pr = problems(root, arms)
    if a.preflight:
        print(json.dumps({"problems": pr, "root": root, "min_free_gib": MIN_FREE_GIB, "free_gib": round(free_gib(), 2)})); return 0 if not pr else 3
    for d in ("state", "logs", "out", "feat"):
        os.makedirs(f"{root}/{d}", exist_ok=True)
    if pr:
        open(root + "/STOP.txt", "w").write("; ".join(pr) + "\n"); log("STOP", pr); print("ZZ A191 END FAIL preflight", flush=True); return 3
    out, feat = root + "/out", root + "/feat"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", A191_B2=B2)
    env.pop("PYTHONPATH", None)
    DUMP, READ = [PY, "-I", "-B", CODE + "/dump_a191.py"], [PY, "-I", "-B", CODE + "/reader_a191.py"]
    reh = ["--every", "14"] if a.rehearse else []
    rd = (["--boot", "100", "--nperm", "6", "--redact"] if a.rehearse else [])
    ok = True
    if a.phase == "all":
        ok = step(root, "selftest", DUMP + ["--selftest", "--arm", "RH_s0", "--out", out, "--threads", "4"], out + "/SELFTEST_A191.json", env, okrc=(0, 3))
    if ok:
        lanes = [[ARMS[0], ARMS[2]], [ARMS[1], ARMS[3]]] if a.phase == "all" else [[ARMS[0]], [ARMS[1]]]

        def lane(items):
            for arm in items:
                cmd = DUMP + ["--arm", arm, "--out", feat, "--threads", "4"] + reh + (["--f0-only"] if a.phase == "detect" else [])
                if not step(root, "dump_" + arm, cmd, f"{feat}/FEAT_{arm}.npz", env):
                    return
        th = [threading.Thread(target=lane, args=(x,)) for x in lanes]; [t.start() for t in th]; [t.join() for t in th]
        ok = not FAIL
    if ok and a.phase == "all":
        ok = step(root, "control1", READ + ["--control1", "--feat-dir", feat, "--out", out], out + "/CONTROL1_A191.json", env, okrc=(0, 3))
    if ok:
        env2 = dict(env, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
        if a.phase == "detect":
            ok = step(root, "detect", READ + ["--detect", "--feat-dir", feat, "--out", out] + rd, out + "/DETECT_A191.json", env2)
        else:
            ok = step(root, "detect", READ + ["--detect", "--feat-dir", feat, "--out", out] + rd, out + "/DETECT_A191.json", env2)
            ok = ok and step(root, "read", READ + ["--read", "--feat-dir", feat, "--out", out] + rd, out + "/RESULT_A191.json", env2)
    if ok:
        fin = out + ("/DETECT_A191.json" if a.phase == "detect" else "/RESULT_A191.json")
        open(root + "/A191.DONE", "w").write(sha256(fin) + "\n")
    log("ZZ A191 END", "OK" if ok else "FAIL " + ",".join(FAIL))
    print("ZZ A191 END", "OK" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
