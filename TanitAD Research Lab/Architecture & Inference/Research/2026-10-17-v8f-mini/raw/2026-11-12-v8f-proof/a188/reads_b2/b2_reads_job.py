#!/usr/bin/env python3
"""b2_reads_job.py -- ON BOX 2 (launch.ps1, jobs/rd188.cmd, which maps F: to a folder inside D:/tanitad/rd188 for this logon session): the ADD188 reads A3/A4 and the ADD189 read, CPU only, two lanes of 4 threads.
Why here: on 2026-12-14 the dev box had 3 to 4.5 GB of free commit memory beside another session's training. The reader scripts are the dev-box files, unedited (sha256 table SHA_KIT.json checked first).
Lane A: for each label extract -> (C0R1Bb only: compare with the dev-box extraction) -> imag -> perclip -> r1 -> delete the arrays. Lane B: reader_a189 extract INT_s0, INT_s1, read-int.
Markers OUT/state/<step>.done (rc, sha); any failure writes OUT/STOP_<lane>.txt and ends that lane. Final line ZZ RD188 END."""
import hashlib, json, os, shutil, subprocess, sys, threading, time
R = "D:/tanitad/rd188"; OUT = R + "/out"; PY = "D:/tanitad/venv/Scripts/python.exe"; K = "F:/TanitAD-scratch/v8proof"
W = K + "/anticopy/b2/read/wua_a188.py"; PC = K + "/anticopy/read2/perclip_a188.py"; RD = K + "/a189/code/reader_a189.py"; TOKD = R + "/tokens_E1_s0"
RUNS = [("A188_C0R1Bb_s0", 9056, "D:/tanitad/a188/run_a188/runs/C0R1Bb_s0"), ("A187_C0R0Bc_s0", 9055, "D:/tanitad/a187/run_a187/runs/C0R0Bc_s0"), ("A188_C0R1Bc_s0", 9057, "D:/tanitad/a188/run_a188/runs/C0R1Bc_s0")]
ENV = dict(os.environ, AC_WORK=OUT + "/anticopy", A188_THREADS="4", A189_THREADS="4", A189_OUT=OUT + "/a189", A189_EXPORTS=R + "/exports", RD_SK=R + "/sk", RD_LAB=R + "/WUA_LABELS.npz", RD_CACHE="D:/tanitad/cache", A188_EVAL_CACHE="D:/tanitad/cache/eval", A189_E0_CACHE="D:/tanitad/cache/eval", CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
LOCK = threading.Lock(); FAIL = []
ts = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(*a):
    with LOCK: print(ts(), *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def step(lane, name, args, must, env=None, okrc=(0,)):
    """one subprocess; done when rc is accepted and the file `must` exists"""
    m = f"{OUT}/state/{name}.done"
    if os.path.exists(m): return True
    free = shutil.disk_usage("D:/").free / 2**30
    if free < 1.2: rc = f"D: free {free:.2f} GiB < 1.2"
    else:
        log("RUN", name); t = time.time()
        with open(f"{OUT}/logs/{name}.log", "ab") as lf: rc = subprocess.call([PY, "-I", "-B", R + "/runwith.py"] + args, env=env or ENV, stdout=lf, stderr=subprocess.STDOUT, creationflags=0x08004000)
        log("RC", name, rc, f"{time.time() - t:.0f}s")
    if rc not in okrc or not os.path.exists(must):
        open(f"{OUT}/STOP_{lane}.txt", "a").write(f"{ts()} {name} rc {rc} file {os.path.exists(must)}\n"); FAIL.append(name); return False
    json.dump({"rc": rc, "file": must, "sha256": sha(must), "ts": ts()}, open(m, "w"), indent=1); return True


def rm(p):
    if os.path.exists(p): sz = os.path.getsize(p); os.remove(p); log("DELETED", p, sz)


def compare(a, b, out):
    """dev-box against box-2 extraction of the same checkpoint: largest absolute and relative difference per array (NaN pattern must agree)"""
    import numpy as np
    A, B = np.load(a), np.load(b); res = {}
    for k in A.files:
        x, y = A[k], B[k]
        if x.dtype.kind in "fc":
            nan = bool((np.isnan(x) == np.isnan(y)).all()); d = np.nanmax(np.abs(x.astype("f8") - y.astype("f8"))) if x.size else 0.0
            res[k] = {"nan_pattern_equal": nan, "max_abs": float(d), "rel": float(d / (np.nanstd(x.astype("f8")) + 1e-12))}
        else: res[k] = {"equal": bool((x == y).all())}
    json.dump(res, open(out, "w"), indent=1); return all(v.get("equal", True) and v.get("nan_pattern_equal", True) and v.get("rel", 0) < 1e-2 for v in res.values())


def lane_a():
    for lab, P, run in RUNS:
        ck = run + "/train/ckpt_last.pt"; s = json.load(open(run + "/RUN_RECORD.json"))["ckpt_sha256"]; n = lab.split("_", 1)[1]
        ext = f"{OUT}/anticopy/{lab}/ext/WUA_RH_s{P}"; im = f"{OUT}/anticopy/{lab}/imag/RESULT_IMAG_s{P}.json"
        if not step("A", "extract_" + lab, [W, "extract", lab, ck, s], ext + ".json"): return
        rm(ext + "_tokgrid.npy")
        dev = R + "/dev/WUA_RH_s9056.npz"
        if P == 9056 and os.path.exists(dev):
            ok = compare(dev, ext + ".npz", OUT + "/COMPARE_DEV_BOX2.json"); log("COMPARE dev box / box 2", "OK" if ok else "FAIL"); rm(dev)
            if not ok: open(f"{OUT}/STOP_A.txt", "a").write(f"{ts()} cross-machine comparison failed\n"); FAIL.append("compare"); return
        if not step("A", "imag_plain_" + lab, [W, "imag", lab, ck, s], im): return
        if not step("A", "perclip_" + n, [PC, "compute", "--label", n, "--ckpt", ck, "--out", OUT + "/perclip", "--banked", im], f"{OUT}/perclip/PERCLIP_{n}.json"): return
        if not step("A", "r1_" + lab, [W, "r1", lab, ext + ".npz", ext + ".json", ck, s], f"{OUT}/anticopy_r1/{lab}/R1_RESULT.json", env=dict(ENV, AC_WORK=OUT + "/anticopy_r1"), okrc=(0, 1)): return
        rm(ext + ".npz"); rm(f"{OUT}/anticopy_r1/{lab}/ext/WUA_RH_s{P}.npz"); log("RUN-DONE", lab)


def lane_b():
    for a in ("INT_s0", "INT_s1"):
        if not step("B", "a189_" + a, [RD, "--extract", a, "--tokens-dir", TOKD], f"{OUT}/a189/STATES_{a}.npz"): return
    step("B", "a189_read", [RD, "--read-int", "--tokens-dir", TOKD], f"{OUT}/a189/RESULT_A189.json")


def wrap(f, lane):
    try: f()
    except Exception as e: open(f"{OUT}/STOP_{lane}.txt", "a").write(f"{ts()} {type(e).__name__}: {e}\n"); FAIL.append(lane); log("EXC", lane, type(e).__name__, e)


def main():
    for d in ("state", "logs", "perclip", "a189"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
    t = json.load(open(R + "/SHA_KIT.json")); bad = [k for k, v in t.items() if not os.path.exists(R + "/" + k) or sha(R + "/" + k) != v]
    log("kit files", len(t), "bad", bad[:5])
    if bad or not os.path.isdir(K) or not os.path.isdir("D:/tanitad/cache/eval/clips"): log("ZZ RD188 END FAIL preflight"); return 2
    th = [threading.Thread(target=wrap, args=x) for x in ((lane_a, "A"), (lane_b, "B"))]; [x.start() for x in th]; [x.join() for x in th]
    log("ZZ RD188 END", "FAIL " + ",".join(FAIL) if FAIL else "OK"); return 1 if FAIL else 0


if __name__ == "__main__": sys.exit(main())
