#!/usr/bin/env python3
"""ac_reads_driver_a188.py (ADD188; derived from ac_reads_driver_a187.py). A3/A4 reads (T0, dev-box CPU) of the THREE pulled box-2 runs: C0R1Bb_s0 (R1 = --wm-rollout-k 10 7 3, fine-tune seed 100, pseudo seed 9056), C0R1Bc_s0 (seed 200, 9057) and the control
C0R0Bc_s0 (seed 200, ADD187's run, pseudo seed 9055, folder A187_C0R0Bc_s0). All three are read at world-model level 2 (vector-free recipe: no act-cons term). ADD185's controls and ADD186's arms are NEVER re-extracted or written here.
Per run: a188_cfg_export.py (pinned-class load check) -> INPUTS_LIST.json -> extract -> plain imag (A2/A3/A4 of ADD155) -> perclip_a188.py compute (per-anchor out-of-fold values from the checkpoint, reproduced against THIS run's imag file to 1e-6) -> control r1 (copy-last on THIS run's extraction).
Two PARENT checkpoints are read per-anchor as well, from their local pulled folders, never re-extracted: A185B2_C0R0Bb_s0 (control of C0R1Bb_s0) and A186_V2Eb_s0 (bar 5: V2Eb_s0 minus C0R0Bb_s0); each reproduces its banked RESULT_IMAG to 1e-6 (parent_perclip).
No reader ceiling (the card has no c* bar). Disk (C: is short): each run's ext/*.npz AND its anticopy_r1 copy are deleted as soon as that run's r1 is done (the JSONs with the sha256 stay; DELETED lines in driver.log); the tokgrid .npy is deleted right after extraction.
Guards: C: free >= 5 GB before each extraction (else STOP.txt), commit floor via cgate (5500 MB). Markers OUT/state, log OUT/driver.log, final OUT/A188_READS_DONE.txt or OUT/STOP.txt. Resumable: relaunching skips done markers.
The kit root is ONE variable (A188_KIT, default F:/TanitAD-scratch/v8proof): a copy of the kit on C: works when F: drops out."""
import hashlib, json, os, shutil, subprocess, sys, threading, time
KIT = os.environ.get("A188_KIT", "F:/TanitAD-scratch/v8proof")          # ONE variable: the kit root (a copy of the kit on C: works when F: drops out)
HERE = KIT + "/anticopy"
RUNS = "C:/Users/Admin/v8proof_runs"
OUT = "C:/Users/Admin/v8proof_reads_a188"
A185 = "C:/Users/Admin/v8proof_reads_a185b2"; A186 = "C:/Users/Admin/v8proof_reads_a186"          # finished parents: read only
TPY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
DPY = "C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe"
CGATE = "E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py"
W = f"{HERE}/b2/read/wua_a188.py"; CFG = f"{HERE}/read2/a188_cfg_export.py"; PERCLIP = f"{HERE}/read2/perclip_a188.py"
RUNLIST = ["C0R0Bc_s0", "C0R1Bb_s0", "C0R1Bc_s0"]; LEVEL = {r: 2 for r in RUNLIST}          # the two box-2 runs in the training order of the chain; every run is read at world-model level 2 (cell L2 k5)
A179_RUNLIST = ["C1P_s0", "NEG3_s0", "C1P_s1", "C0R0_s2", "C1P_s2"]
A180_RUNLIST = ["L1F_s0", "U2_s0"]
A181_RUNLIST = ["U2M77_s0", "U2D3_s0"]          # ADD181 labels: registered before the ADD182 / ADD184 / box-2 labels (their pseudo seeds precede them)
A182_RUNLIST = ["U2D10_s0", "U2D30_s0"]          # ADD182 labels (pseudo seeds 9038, 9039)
A184_RUNLIST = ["V2T_s0", "V2Tb_s0"]          # ADD184 labels (pseudo seeds 9040, 9041; registered before the box-2 slots, never re-read here)
SLOTS_B2 = ["A185B2_V2DB_s0", "A185B2_V2DBb_s0", "RSV_9044", "RSV_9045", "RSV_9046", "A185B2_C0R0B_s0", "A185B2_C0R0Bb_s0", "A185B2_V2TB_s0"]          # ADD185's run map: pseudo seeds 9042, 9043, three reserved, 9047, 9048, 9049 (same list as wua_b2.py)
SLOTS_A186 = ["A186_V2E_s0", "A186_V2Eb_s0", "A186_V2F_s0", "A186_V2Fb_s0"]          # ADD186's run map: 9050-9053 (same list as wua_a186.py)
SLOTS_A187 = ["A187_V2Fc_s0", "A187_C0R0Bc_s0"]          # ADD187's run map: 9054 (V2Fc_s0, never trained), 9055 C0R0Bc_s0 (same list as wua_a187.py)
SLOTS = ["A188_C0R1Bb_s0", "A188_C0R1Bc_s0"]          # this card's run map: 9056 C0R1Bb_s0, 9057 C0R1Bc_s0 (same list as wua_a188.py)
LABEL_OF = {"C0R0Bc_s0": "A187_C0R0Bc_s0", "C0R1Bb_s0": "A188_C0R1Bb_s0", "C0R1Bc_s0": "A188_C0R1Bc_s0"}
ORDER = [LABEL_OF[r] for r in RUNLIST]          # processing order: the control (ADD187's run), then the arms in the chain's training order
A157_RUNLIST = ["C0R0_s0", "C1R1_s0", "C1R0_s0", "C0R1_s0", "C0R0_s1", "C1R1_s1", "C1R0_s1", "C0R1_s1", "C0R0b_s0", "NEG_s0"]
PSEUDO = ["CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1", "r1", "r3", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1", "AXRK4_s0", "AXRK4_s1", "AXC1_s0", "AXC1_s1", "AXC1D_s0", "AXC1D_s1"] + ["A157_" + r for r in A157_RUNLIST] + ["A179_" + r for r in A179_RUNLIST] + ["A180_" + r for r in A180_RUNLIST] + ["A181_" + r for r in A181_RUNLIST] + ["A182_" + r for r in A182_RUNLIST] + ["A184_" + r for r in A184_RUNLIST] + SLOTS_B2 + SLOTS_A186 + SLOTS_A187 + SLOTS
SEED = lambda label: 9000 + PSEUDO.index(label)
assert [SEED("A184_" + r) for r in A184_RUNLIST] == [9040, 9041] and [SEED("A186_" + r) for r in ("V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0")] == [9050, 9051, 9052, 9053] and [SEED(LABEL_OF[r]) for r in ("C0R0Bc_s0", "C0R1Bb_s0", "C0R1Bc_s0")] == [9055, 9056, 9057] and [SEED("A185B2_" + r) for r in ("C0R0B_s0", "C0R0Bb_s0", "V2DB_s0")] == [9047, 9048, 9042] and [SEED("A182_" + r) for r in A182_RUNLIST] == [9038, 9039]
LANES = int(os.environ.get("AC_LANES", "2")); FLOOR_MB = os.environ.get("AC_FLOOR_MB", "5500")
os.makedirs(f"{OUT}/state", exist_ok=True)
ENV = dict(os.environ, AC_WORK=f"{OUT}/anticopy", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", A188_THREADS="2")
ENV_R1 = dict(ENV, AC_WORK=f"{OUT}/anticopy_r1")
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


def sh(name, args, timeout=4 * 3600, env=None):
    """one gated subprocess; returns rc; log to OUT/logs/<name>.log"""
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    cmd = [DPY, "-I", CGATE, FLOOR_MB, "7200", "--", TPY, "-I", "-B"] + args
    log("RUN", name, " ".join(args[:4]))
    with open(f"{OUT}/logs/{name}.log", "ab") as lf:
        p = subprocess.Popen(cmd, env=env or ENV, stdout=lf, stderr=subprocess.STDOUT)
        try: rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired: p.kill(); rc = 124
    log("RC", name, rc); return rc


def inputs_list(label, ckpt, s, extra=None):
    with LOCK:
        p = f"{OUT}/INPUTS_LIST.json"
        d = json.load(open(p)) if os.path.exists(p) else {}
        d[label] = dict({"ckpt": ckpt, "sha256": s}, **(extra or {}))
        json.dump(d, open(p, "w"), indent=1)


def extract(label, ckpt, s):
    n = f"extract_{label}"
    if done(n): return True
    if free_c_gb() < 5: stop(f"C: free {free_c_gb():.1f} GB < 5 before {n}"); return False
    rc = sh(n, [W, "extract", label, ckpt, s])
    P = SEED(label); ext = f"{OUT}/anticopy/{label}/ext"
    tg = f"{ext}/WUA_RH_s{P}_tokgrid.npy"
    if os.path.exists(tg):                                  # own temp, re-creatable by the extraction, not read by imag
        sz = os.path.getsize(tg); os.remove(tg); log("DELETED", tg, sz, "bytes (tokgrid, own temp)")
    js = f"{ext}/WUA_RH_s{P}.json"
    if rc != 0 or not os.path.exists(js) or "npz_sha256" not in open(js).read(): stop(f"{n} rc {rc}"); return False
    mark(n, {"rc": rc, "ckpt": ckpt, "ckpt_sha256": s, "npz": f"{ext}/WUA_RH_s{P}.npz", "npz_sha256": json.load(open(js))["npz_sha256"], "ts": ts(), "pseudo_seed": P}); return True


def imag(label, ckpt, s):
    n = f"imag_plain_{label}"
    if done(n): return True
    rc = sh(n, [W, "imag", label, ckpt, s])
    res = f"{OUT}/anticopy/{label}/imag/RESULT_IMAG_s{SEED(label)}.json"
    if rc != 0 or not os.path.exists(res): stop(f"{n} rc {rc}"); return False
    mark(n, {"rc": rc, "result": res, "result_sha256": sha(res), "ts": ts()}); return True


def r1(label, ckpt, s):
    n = f"r1_{label}"
    if done(n): return True
    src = f"{OUT}/anticopy/{label}/ext/WUA_RH_s{SEED(label)}"
    rc = sh(n, [W, "r1", label, src + ".npz", src + ".json", ckpt, s], env=ENV_R1)
    rp = f"{OUT}/anticopy_r1/{label}/R1_RESULT.json"
    if not os.path.exists(rp): stop(f"{n} rc {rc}, no R1_RESULT.json"); return False
    mark(n, {"rc": rc, "pass": json.load(open(rp))["pass"], "ts": ts()}); return True        # a failed r1 is a control FAILURE for the assembler (INVALID), not a driver stop


def perclip(run, ckpt, banked, label=None):
    """per-anchor out-of-fold values of one checkpoint (perclip_a188.py compute), reproduced against `banked` (that run's own RESULT_IMAG) to 1e-6. A failed reproduction is a control FAILURE for the assembler, not a driver stop: the JSON is kept."""
    n = f"perclip_{run}"
    if done(n): return True
    out = f"{OUT}/perclip"
    rc = sh(n, [PERCLIP, "compute", "--label", run, "--ckpt", ckpt, "--out", out, "--banked", banked])
    rp = f"{out}/PERCLIP_{run}.json"
    if not os.path.exists(rp) or not os.path.exists(f"{out}/PERCLIP_{run}.npz"): stop(f"{n} rc {rc}, no PERCLIP_{run}.json / npz"); return False
    mark(n, {"rc": rc, "reproduces_1e-6": json.load(open(rp)).get("reproduces_1e-6"), "ts": ts()}); return True


def parent_perclip(run, folder, banked):
    """the two parent checkpoints, read from their local pulled folders (nothing is extracted, nothing is written there)"""
    ck = f"{RUNS}/{folder}/train/ckpt_last.pt"
    if not os.path.exists(ck): stop(f"parent checkpoint {ck} absent"); return False
    if not os.path.exists(banked): stop(f"parent banked imag {banked} absent"); return False
    return perclip(run, ck, banked)


def sweep_own_temp(label):
    """C: is short: once a run's r1 and perclip are both done, delete its extraction arrays (*.npz, *.npy under its ext folder and under its anticopy_r1 copy: own temp, re-creatable from the pulled checkpoint). The result JSONs and their sha256 stay
    (R1_RESULT.json, RESULT_IMAG, WUA_RH_*.json, PERCLIP_*.json). Deleted by literal absolute path, logged as DELETED path bytes."""
    if not (done(f"r1_{label}") and done(f"perclip_{label[len(label.split('_')[0]) + 1:]}")): return
    for top in (f"{OUT}/anticopy/{label}/ext", f"{OUT}/anticopy_r1/{label}"):
        for r, _, fs in os.walk(top):
            for n in fs:
                if n.endswith((".npz", ".npy")):
                    p = os.path.join(r, n); sz = os.path.getsize(p); os.remove(p); log("DELETED", p.replace(os.sep, "/"), sz, "bytes (own temp)")


def do_run(label):
    run = label.split("_", 1)[1]
    d = f"{RUNS}/{label}"
    while not STOP.is_set() and not os.path.exists(f"{d}/PULLED.txt"): time.sleep(60)
    if STOP.is_set(): return
    if not done(f"cfg_{label}"):
        rc = sh(f"cfgexport_{label}", [CFG, run]); mark(f"cfg_{label}", {"rc": rc, "ts": ts()})
        if rc != 0: stop(f"a188_cfg_export {run} rc {rc}"); return
    ce = json.load(open(f"{OUT}/exports/{run}/CFG_EXPORT.json"))
    rr = json.load(open(f"{d}/RUN_RECORD.json"))
    ck, s = ce["evaluated_ckpt"], ce["evaluated_sha256"]
    if sha(f"{d}/train/ckpt_last.pt") != rr["ckpt_sha256"] or ce["trained_sha256"] != rr["ckpt_sha256"] or sha(ck) != s or not ce["PASS"]:
        stop(f"{label} ckpt/export sha mismatch"); return
    inputs_list(label, ck, s, {"trained_ckpt_sha256": rr["ckpt_sha256"], "argv_sha256": rr["argv_sha256"], "dropped_cfg": ce["dropped_cfg"]})
    if not extract(label, ck, s): return
    if not imag(label, ck, s): return
    if not perclip(run, ck, f"{OUT}/anticopy/{label}/imag/RESULT_IMAG_s{SEED(label)}.json"): return
    r1(label, ck, s)
    if STOP.is_set(): return
    sweep_own_temp(label)
    log("RUN-DONE", label)


def worker(q):
    while not STOP.is_set():
        with LOCK:
            if not q: return
            t = q.pop(0)
        try: t()
        except Exception as e: stop(f"worker exception {type(e).__name__}: {e}")


def main():
    log("a188 reads driver start pid", os.getpid(), "lanes", LANES)
    q = [(lambda: parent_perclip("C0R0Bb_s0", "A185B2_C0R0Bb_s0", f"{A185}/anticopy/A185B2_C0R0Bb_s0/imag/RESULT_IMAG_s9048.json")), (lambda: parent_perclip("V2Eb_s0", "A186_V2Eb_s0", f"{A186}/anticopy/A186_V2Eb_s0/imag/RESULT_IMAG_s9051.json"))] + [(lambda r=r: do_run(r)) for r in ORDER]
    th = [threading.Thread(target=worker, args=(q,)) for _ in range(LANES)]
    [t.start() for t in th]; [t.join() for t in th]
    if STOP.is_set(): log("ended by STOP"); return 3
    open(f"{OUT}/A188_READS_DONE.txt", "w").write(f"{ts()} cfg-check + extract + plain imag + perclip + r1 done for {ORDER}; parent perclip done for C0R0Bb_s0 and V2Eb_s0\n"); log("A188_READS_DONE"); return 0


if __name__ == "__main__":
    sys.exit(main())
