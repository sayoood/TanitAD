"""box2_a5t1_queue.py -- card ADD160 part A on box 2: 9 T1-kin rollouts (model seeds 0, 1, 2 x arms A5T_M0, A5T_ML, A5T_MC), one at a time.

Row-a settings of card ADD139 (H_R0K) through the mask seam a5t1_mask.py; inputs read from D:/tanitad/rhacc10k (tree, build, inputs, pins) and
D:/tanitad/cache, outputs under D:/tanitad/a5t1/runs. --dry prints the argv lines and runs nothing.
Stops (prints 'QUEUE-PAUSED STOP <why>' so the dev-box chain ends, and writes D:/tanitad/a5t1/STOP.txt): a STOP file exists; a sha256 differs
from this file's table; a run exits non-zero; D: below 1.5 GB; free VRAM below 2.5 GB; an output folder without its done file; a dump count
other than 141. A run whose done file exists is skipped. Ends with 'QUEUE-COMPLETE'.
"""
import hashlib, json, os, subprocess, sys, time

sys.dont_write_bytecode = True
ROOT = "D:/tanitad/a5t1"
RH = "D:/tanitad/rhacc10k"
PY = "D:/tanitad/venv/Scripts/python.exe"
CACHE = "D:/tanitad/cache"
SEEDS = (0, 1, 2)
ARMS = ("A5T_M0", "A5T_ML", "A5T_MC")
MASK = {"A5T_M0": "M0", "A5T_ML": "ML", "A5T_MC": "MC"}
SHA = {
    RH + "/inputs/RH_s0/ckpt_last.pt": "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5",
    RH + "/inputs/RH_s1/ckpt_last.pt": "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9",
    RH + "/inputs/RH_s2/ckpt_last.pt": "0ba5d78e766b6fd1575937bb0659757ab0b091f4c1bf54835ee81c01ba6064eb",
    RH + "/build/v8f_t1_eval_reader_rule_rzgfh.py": "373ffe72f2655c35d8c5033867cc5b37268ece2eb21a41d5d865fb8dcbb517b9",
    RH + "/tree/stack/scripts/v8f_t1_eval.py": "61e140edb9da01acbbba4eef81e74bbb68b57e2ff31842e05958759446d97397",
    RH + "/pins/eval_grid_windows.json": "659c3b65e364ea5de87a4e17d076eba5645df95cdcf39d8abc08caab1b2d594c",
    RH + "/pins/join_eval141.npz": "f0ea722f59c1a4d8ba81ce7f9b204dd3a28950fc1c16778f63c2962786e5206a",
    ROOT + "/kit/a5t1_mask.py": "31b98c2d9c41d9c7d08e255abf8e3a15a50aeee6549f335e5d3ddfc2bc42b86d",
    ROOT + "/kit/CELLS_A5T1.npz": "2f9df4e4eef3b748421d3d2664efaaf95b349475ed50ac57c06fa1ebe8e67cb3",
    ROOT + "/kit/cellmean.npy": "2ba1d719cef02820fdf5e304cf2502305ad50680df16ecc22c00262fcb3b0e02",
}
MIN_FREE_GB, MIN_VRAM_MIB, TIMEOUT_S = 1.5, 2560, 3600


class Stop(Exception):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def runs():
    out = []
    for k in SEEDS:
        for arm in ARMS:
            key = "%s_s%d" % (arm, k)
            od = "%s/runs/%s" % (ROOT, key)
            tag = key + "_m10_causal_heads"
            argv = [PY, ROOT + "/kit/a5t1_mask.py", "--mask", MASK[arm], "--cells", ROOT + "/kit/CELLS_A5T1.npz", "--cellmean", ROOT + "/kit/cellmean.npy",
                    "--inner", RH + "/build/v8f_t1_eval_reader_rule_rzgfh.py", "--mask-log", od + "/ticks/mask_log_%s.json" % key,
                    "--tree", RH + "/tree", "--form", "R0", "--kappa-max", "0.2", "--acc-gain", "0", "--path-exec",
                    "--readout", "causal_g", "--readout-log", od + "/ticks/readout_log_%s.json" % key,
                    "run", "--ckpt", RH + "/inputs/RH_s%d/ckpt_last.pt" % k, "--tag", tag, "--tracks", CACHE + "/native_tracks.pt",
                    "--eval-cache", CACHE, "--eval-grid", RH + "/pins/eval_grid_windows.json", "--eval-join", RH + "/pins/join_eval141.npz",
                    "--out-dir", od, "--replan-steps", "10", "--nav", "deadreckon", "--scene", "logged", "--schedule", "periodic",
                    "--limit", "causal", "--dump-ticks", od + "/ticks", "--dump-heads", "--no-analyze", "--device", "cuda"]
            out.append({"key": key, "outdir": od, "tag": tag, "argv": argv})
    return out


def env():
    e = dict(os.environ)
    e.update({"HF_HOME": "D:/tanitad/hf", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": RH + "/tree/stack", "DISTRULE_DIR": RH + "/build",
              "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
              "OPENBLAS_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4", "ATEN_CPU_CAPABILITY": "avx2", "ONEDNN_MAX_CPU_ISA": "AVX2",
              "DNNL_MAX_CPU_ISA": "AVX2", "MKL_ENABLE_INSTRUCTIONS": "AVX2",
              "NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL", "TEMP": "D:\\tanitad\\tmp", "TMP": "D:\\tanitad\\tmp"})
    return e


def vram():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8", timeout=60)
        return float(o.stdout.strip().splitlines()[0])
    except Exception:
        return None


def execute(argv, e, log, timeout):
    flags = 0x00004000 | 0x08000000 if os.name == "nt" else 0
    with open(log, "ab") as lf:
        p = subprocess.Popen(argv, env=e, stdout=lf, stderr=subprocess.STDOUT, creationflags=flags)
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes
                ctypes.windll.kernel32.SetProcessAffinityMask(wintypes.HANDLE(int(p._handle)), 0xFF)
            except Exception:
                pass
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
            return 124


def run_one(r, e):
    import shutil
    done = r["outdir"] + "/RUN_DONE.json"
    if os.path.exists(done):
        print("skip (done)", r["key"], flush=True); return
    if os.path.exists(ROOT + "/STOP.txt"):
        raise Stop("STOP-FILE-PRESENT")
    if os.path.exists(r["outdir"]):
        raise Stop("OUTPUT-EXISTS-WITHOUT-DONE " + r["outdir"])
    fd = shutil.disk_usage("D:/").free / 1073741824.0
    if fd < MIN_FREE_GB:
        raise Stop("DISK-LOW %.2f GB" % fd)
    v = vram()
    if v is None or v < MIN_VRAM_MIB:
        raise Stop("VRAM %s" % v)
    os.makedirs(r["outdir"] + "/ticks")
    t0 = now()
    json.dump({"arm": r["key"], "argv": r["argv"], "start": t0}, open(r["outdir"] + "/argv.json", "w"), indent=1)
    rc = execute(r["argv"], e, r["outdir"] + "/t1.log", TIMEOUT_S)
    if rc != 0:
        raise Stop("ROLLOUT-RC %s %s" % (rc, r["key"]))
    dd = "%s/dump_%s" % (r["outdir"], r["tag"])
    n = len([x for x in os.listdir(dd) if x.startswith("ep") and x.endswith(".npz")]) if os.path.isdir(dd) else 0
    if n != 141:
        raise Stop("DUMP-COUNT %d %s" % (n, r["key"]))
    json.dump({"arm": r["key"], "rc": rc, "start": t0, "end": now(), "dump_files": n}, open(done, "w"))
    print("done", r["key"], t0, now(), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    R = runs()
    if "--dry" in argv:
        for i, r in enumerate(R, 1):
            print("RUN %02d %s" % (i, r["key"]))
            print("CMD: " + " ".join(r["argv"]))
        print("DRY: %d runs listed, nothing executed" % len(R))
        return 0
    try:
        for p, want in SHA.items():
            if not os.path.isfile(p):
                raise Stop("MISSING-INPUT " + p)
            got = sha256(p)
            if got != want:
                raise Stop("SHA %s %s" % (p, got))
        os.makedirs(ROOT + "/runs", exist_ok=True)
        e = env()
        for r in R:
            run_one(r, e)
    except Stop as ex:
        with open(ROOT + "/STOP.txt", "w", encoding="utf-8") as f:
            f.write("%s %s\n" % (now(), ex))
        print("QUEUE-PAUSED STOP", ex, now(), flush=True)
        return 3
    print("QUEUE-COMPLETE", now(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
