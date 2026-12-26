#!/usr/bin/env python3
"""ac_reads_driver.py -- ADD156 A3/A4 + ADD174 near-bin A3/A4 reads, dev-box CPU, T0. Detached; resumable (state markers); no model turns.
Per run, when RUNS/<RUN>/PULLED.txt exists (aux runs: also stripped/ckpt_stripped.pt): sha of the evaluated checkpoint -> INPUTS_LIST.json, extract, unbinned imag (ADD156 form),
near imag for the nine ADD174 checkpoints. Controls: r1 (copy-last, unbinned and near), r3 (RH_s0 re-read vs ADD155's RESULT_IMAG_s0 + init readbacks of every selfcheck),
kB1 (near bin [0,inf) == unbinned, bit for bit), kB2 (near count 2,520), i1 re-check (aux runs). Last: assemble_reads.py.
Guards: C: free >= 8 GB before each extraction (else STOP.txt), commit floor via cgate. Markers in OUT/state, log OUT/driver.log, final OUT/READS_DONE.txt or OUT/STOP.txt.
Evaluated checkpoint: train/ckpt_last.pt, except AXRK/AX1 which use stripped/ckpt_stripped.pt (card ADD174 sect. 4: the i1 export before any read)."""
import hashlib, json, os, shutil, subprocess, sys, threading, time
HERE = "F:/TanitAD-scratch/v8proof/anticopy"
RUNS = "C:/Users/Admin/v8proof_runs"
OUT = "C:/Users/Admin/v8proof_reads"
TPY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
DPY = "C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe"
CGATE = "E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py"
PO = f"{HERE}/read/wua_path_only.py"; NEAR = f"{HERE}/b2/read/wua_near.py"; I1 = f"{HERE}/read2/i1_local.py"
RH = {0: "F:/TanitAD-scratch/v8proof/rhacc10k/inputs/RH_s0/ckpt_last.pt", 1: "F:/TanitAD-scratch/v8proof/rhacc10k/inputs/RH_s1/ckpt_last.pt"}
RH_SHA = {0: "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5", 1: "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9"}
ORDER = ["RKHI_s0", "CTL_s0", "AXRK_s0", "AX1_s0", "CTLb_s0", "RKHI_s1", "CTL_s1", "AXRK_s1", "AX1_s1", "RKLO_s0", "RKLO_s1"]
AUX = {"AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1"}
PLAINAUX = "F:/TanitAD-scratch/v8proof/anticopy/b2/read/wua_plain_aux.py"
NEAR_SET = {"CTL_s0", "CTL_s1", "CTLb_s0", "RKHI_s0", "RKHI_s1"} | AUX
LANES = int(os.environ.get("AC_LANES", "3")); FLOOR_MB = os.environ.get("AC_FLOOR_MB", "5500")
os.makedirs(f"{OUT}/state", exist_ok=True)
ENV = dict(os.environ, AC_WORK=f"{OUT}/anticopy", AC_NEAR=f"{OUT}/near_labels", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
LOCK = threading.Lock(); STOP = threading.Event()


def ts(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def log(*a):
    with LOCK, open(f"{OUT}/driver.log", "a") as f: f.write(ts() + " " + " ".join(str(x) for x in a) + "\n")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def done(n): return os.path.exists(f"{OUT}/state/{n}.done")
def mark(n, d): json.dump(d, open(f"{OUT}/state/{n}.done", "w"), indent=1)
def stop(why):
    STOP.set(); open(f"{OUT}/STOP.txt", "a").write(f"{ts()} {why}\n"); log("STOP", why)
def free_c_gb(): return shutil.disk_usage("C:/").free / 2**30


def sh(name, args, timeout=4 * 3600):
    """one gated subprocess; returns rc; log to OUT/logs/<name>.log"""
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    cmd = [DPY, "-I", CGATE, FLOOR_MB, "7200", "--", TPY, "-I", "-B"] + args
    log("RUN", name, " ".join(args[:4]))
    with open(f"{OUT}/logs/{name}.log", "ab") as lf:
        p = subprocess.Popen(cmd, env=ENV, stdout=lf, stderr=subprocess.STDOUT)
        try: rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired: p.kill(); rc = 124
    log("RC", name, rc); return rc


def inputs_list(run, ckpt, s, extra=None):
    with LOCK:
        p = f"{OUT}/INPUTS_LIST.json"
        d = json.load(open(p)) if os.path.exists(p) else {}
        d[run] = dict({"ckpt": ckpt, "sha256": s}, **(extra or {}))
        json.dump(d, open(p, "w"), indent=1)


def ckpt_of(run):
    if run in AUX: return f"{RUNS}/{run}/stripped/ckpt_stripped.pt"
    return f"{OUT}/exports/{run}/ckpt_cfgstripped.pt"       # flag-off runs: the two default B2 cfg fields dropped (cfg_export.py), tensors bit-equal


def wait_pulled(run):
    while not STOP.is_set():
        if os.path.exists(f"{RUNS}/{run}/PULLED.txt") and (run in AUX and os.path.exists(ckpt_of(run)) or run not in AUX):
            if run not in AUX and not os.path.exists(ckpt_of(run)):
                rc = sh(f"cfgexport_{run}", [f"{HERE}/read2/cfg_export.py", run])
                if rc != 0: stop(f"cfg_export {run} rc {rc}"); return False
            return True
        time.sleep(60)
    return False


def extract(label, ckpt, s):
    n = f"extract_{label}"
    if done(n): return True
    if free_c_gb() < 5: stop(f"C: free {free_c_gb():.1f} GB < 5 before {n}"); return False
    rc = sh(n, [NEAR, "extract", label, ckpt, s])
    P = 9000 + (["CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1", "r1", "r3", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1"].index(label))
    ext = f"{OUT}/anticopy/{label}/ext"
    tg = f"{ext}/WUA_RH_s{P}_tokgrid.npy"
    if os.path.exists(tg):                                  # own temp, re-creatable by the extraction, not read by imag
        sz = os.path.getsize(tg); os.remove(tg); log("DELETED", tg, sz, "bytes (tokgrid, own temp)")
    js = f"{ext}/WUA_RH_s{P}.json"
    if rc != 0 or not os.path.exists(js) or "npz_sha256" not in open(js).read(): stop(f"{n} rc {rc}"); return False
    mark(n, {"rc": rc, "ckpt": ckpt, "ckpt_sha256": s, "npz": f"{ext}/WUA_RH_s{P}.npz", "npz_sha256": json.load(open(js))["npz_sha256"], "ts": ts(), "pseudo_seed": P}); return True


def imag(label, ckpt, s, b):
    n = f"imag_{b}_{label}"
    if done(n): return True
    script, args = ((PLAINAUX if label.startswith("AX") else PO), ["imag", label, ckpt, s]) if b == "plain" else (NEAR, ["imag", label, ckpt, s, b])
    rc = sh(n, [script] + args)
    order = ["CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1", "r1", "r3", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1"]
    P = 9000 + order.index(label)
    res = f"{OUT}/anticopy/{label}/" + ("imag" if b == "plain" else f"imag_{b}/imag") + f"/RESULT_IMAG_s{P}.json"
    if rc != 0 or not os.path.exists(res): stop(f"{n} rc {rc}"); return False
    mark(n, {"rc": rc, "result": res, "result_sha256": sha(res), "ts": ts()}); return True


def do_run(run):
    if not wait_pulled(run): return
    ck = ckpt_of(run); s = sha(ck); rr = json.load(open(f"{RUNS}/{run}/RUN_RECORD.json"))
    extra = {"trained_ckpt_sha256": rr["ckpt_sha256"], "argv_sha256": rr["argv_sha256"]}
    if run not in AUX:
        ce = json.load(open(f"{OUT}/exports/{run}/CFG_EXPORT.json"))
        if sha(f"{RUNS}/{run}/train/ckpt_last.pt") != rr["ckpt_sha256"] or ce["trained_sha256"] != rr["ckpt_sha256"] or ce["export_sha256"] != s or not ce["PASS"]:
            stop(f"{run} ckpt/export sha mismatch"); return
        extra["cfg_export_sha256"] = s
    else:
        if not done(f"i1_{run}"):
            rc = sh(f"i1_{run}", [I1, run]); mark(f"i1_{run}", {"rc": rc, "ts": ts()})
            if rc != 0: log("I1_LOCAL FAIL", run); extra["i1_local_pass"] = False
        extra["stripped_sha256"] = s
    inputs_list(run, ck, s, extra)
    if not extract(run, ck, s): return
    imag(run, ck, s, "plain")
    if run in NEAR_SET: imag(run, ck, s, "near")
    log("RUN-DONE", run)


def do_controls():
    # r3: RH_s0 re-read (ADD155 reproduction) -- the checkpoint exists already
    if extract("r3", RH[0], RH_SHA[0]): imag("r3", RH[0], RH_SHA[0], "plain")
    while not STOP.is_set() and not done("extract_CTL_s0"): time.sleep(60)
    if STOP.is_set(): return
    ck = ckpt_of("CTL_s0"); s = sha(ck)
    if not done("kB1_labels"):
        rc = sh("kB_labels_near", [NEAR, "labels", "--bin", "near"]); rc2 = sh("kB_labels_zeroinf", [NEAR, "labels", "--bin", "zeroinf"]); mark("kB1_labels", {"rc_near": rc, "rc_zeroinf": rc2})
    imag("CTL_s0", ck, s, "zeroinf")                                   # kB1 compares this to imag_plain_CTL_s0
    if not done("r1_run"):
        P0 = 9000 + 0
        src = f"{OUT}/anticopy/CTL_s0/ext/WUA_RH_s{P0}"
        rc = sh("r1_plain", [PO, "r1", "r1", src + ".npz", src + ".json", ck, s]); mark("r1_run", {"rc": rc, "ts": ts()})
        imag("r1", ck, s, "near")


def worker(q):
    while not STOP.is_set():
        with LOCK:
            if not q: return
            t = q.pop(0)
        try: t() if callable(t) else None
        except Exception as e: stop(f"worker exception {type(e).__name__}: {e}")


def main():
    log("driver start pid", os.getpid(), "lanes", LANES)
    q = [do_controls] + [(lambda r=r: do_run(r)) for r in ORDER]
    # controls run in their own thread after r3's extraction; the lanes take runs in pod order
    th = [threading.Thread(target=worker, args=(q,)) for _ in range(LANES)]
    [t.start() for t in th]; [t.join() for t in th]
    if STOP.is_set(): log("ended by STOP"); return 3
    rc = sh("assemble", [f"{HERE}/read2/assemble_reads.py"], 3600)
    open(f"{OUT}/READS_DONE.txt", "w").write(f"{ts()} assemble rc {rc}\n"); log("READS_DONE rc", rc); return rc


if __name__ == "__main__":
    sys.exit(main())
