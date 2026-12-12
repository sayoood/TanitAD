#!/usr/bin/env python3
"""ac_reads_driver_a185.py (ADD185 ACTCONS-V2; derived from ac_reads_driver_a181.py, unedited). A3/A4 reads (T0, dev-box CPU) of the two pulled runs A185_<RUN> = V2D_s0 and V2Db_s0 (both level 2, the vector target, W = 3 x ADD184's W_V = 1.44987e-05 of PROBES_ADD185.json; fine-tune seeds 0 and 100; pseudo seeds 9042 and 9043) (wua_a185.py).
Per run: a185_cfg_export.py (pinned-class load check) -> INPUTS_LIST.json -> extract -> plain imag (A2/A3/A4 of ADD155; A4 level 2 k=5 and level 1 k=10) -> control r1 (copy-last on THIS arm's extraction; MSE(imag)-MSE(copy) == 0.0 on every A3 cell)
-> reader ceiling c*_X at level 2 (actcons180/read/reader_ceiling_a180.py --level 2, on THIS arm's own extraction; the extraction npz is kept). No level-1 arm.
Control r3 (as in a157/a179/a180): RH_s0 re-read (label r3, pseudo seed 9008, the same seed and read as ADD157's r3) vs ADD155's RESULT_IMAG_s0, assembled by assemble_a185.py.
Reused (NOT re-read): C0R0_s0 of ADD157 (C:/Users/Admin/v8proof_reads_a157): its A3/A4 result is banked; this driver computes its reader ceiling at level 2 on its extraction (section 6 ceiling control: 0.169 at L2 k5). U2_s0 (ADD180), U2D3_s0 and U2M77_s0 (ADD181, read from RESULT_A181.json), NEG3_s0 (ADD179) and C0R0b_s0 (ADD157) are read by the assembler from their banked files.
Beside, deciding nothing: own-probe readings (own_probe_read180.py) of each new arm and of C0R0_s0, into OUT/beside/OWN_PROBE_READ_A185.json (a failure here is logged, never a STOP).
Guards: C: free >= 5 GB before each extraction (else STOP.txt), commit floor via cgate (5500 MB). Markers OUT/state, log OUT/driver.log, final OUT/A185_READS_DONE.txt or OUT/STOP.txt. Resumable: relaunching skips done markers.
Own temp: each extraction's tokgrid .npy is deleted after extraction (re-creatable; logged in driver.log as DELETED path bytes)."""
import hashlib, json, os, shutil, subprocess, sys, threading, time
HERE = "F:/TanitAD-scratch/v8proof/anticopy"
RUNS = "C:/Users/Admin/v8proof_runs"
OUT = "C:/Users/Admin/v8proof_reads_a185"
A157 = "C:/Users/Admin/v8proof_reads_a157"
TPY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
DPY = "C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe"
CGATE = "E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py"
W = f"{HERE}/b2/read/wua_a185.py"; CFG = f"{HERE}/read2/a185_cfg_export.py"; CEIL = "F:/TanitAD-scratch/v8proof/actcons180/read/reader_ceiling_a180.py"; OWNP = "F:/TanitAD-scratch/v8proof/actcons180/read/own_probe_read180.py"
PROBE_DIR = "F:/TanitAD-scratch/v8proof/actcons180/probe"; G_B = "F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s0.pt"
RH0 = "F:/TanitAD-scratch/v8proof/rhacc10k/inputs/RH_s0/ckpt_last.pt"
RH0_SHA = "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5"
RUNLIST = ["V2D_s0", "V2Db_s0"]; LEVEL = {"V2D_s0": 2, "V2Db_s0": 2}          # the world-model level each arm trains and is read at (card section 2)
A179_RUNLIST = ["C1P_s0", "NEG3_s0", "C1P_s1", "C0R0_s2", "C1P_s2"]
A180_RUNLIST = ["L1F_s0", "U2_s0"]
A181_RUNLIST = ["U2M77_s0", "U2D3_s0"]          # ADD181 labels: registered before the ADD182 / ADD184 / ADD185 labels (their pseudo seeds precede them)
A182_RUNLIST = ["U2D10_s0", "U2D30_s0"]          # ADD182 labels (pseudo seeds 9038, 9039)
A184_RUNLIST = ["V2T_s0", "V2Tb_s0"]          # ADD184 labels (pseudo seeds 9040, 9041; their extractions are read by the comparators, never re-read here): registered before the ADD185 ones, so V2D_s0 = 9042 and V2Db_s0 = 9043
ORDER = ["A185_" + r for r in RUNLIST]
A157_RUNLIST = ["C0R0_s0", "C1R1_s0", "C1R0_s0", "C0R1_s0", "C0R0_s1", "C1R1_s1", "C1R0_s1", "C0R1_s1", "C0R0b_s0", "NEG_s0"]
PSEUDO = ["CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1", "r1", "r3", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1", "AXRK4_s0", "AXRK4_s1", "AXC1_s0", "AXC1_s1", "AXC1D_s0", "AXC1D_s1"] + ["A157_" + r for r in A157_RUNLIST] + ["A179_" + r for r in A179_RUNLIST] + ["A180_" + r for r in A180_RUNLIST] + ["A181_" + r for r in A181_RUNLIST] + ["A182_" + r for r in A182_RUNLIST] + ["A184_" + r for r in A184_RUNLIST] + ORDER
SEED = lambda label: 9000 + PSEUDO.index(label)
assert [SEED("A184_" + r) for r in A184_RUNLIST] == [9040, 9041] and [SEED(l) for l in ORDER] == [9042, 9043] and [SEED("A182_" + r) for r in A182_RUNLIST] == [9038, 9039]
REUSED = {"A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027}          # reused controls whose extractions are read for the ceiling only, at level 2 (L2 k5; ADD185 has no level-1 arm): C0R0_s0 (seed 0) and C0R0b_s0 (seed 100; only its L1 k10 c* is banked, ADD185 computes the L2 one)
LANES = int(os.environ.get("AC_LANES", "2")); FLOOR_MB = os.environ.get("AC_FLOOR_MB", "5500")
os.makedirs(f"{OUT}/state", exist_ok=True)
ENV = dict(os.environ, AC_WORK=f"{OUT}/anticopy", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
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


def ceiling(label, npz, level):
    """reader ceiling c*_X on one extraction at one world-model level (its own states and fold models); the extraction is kept"""
    n = f"ceiling_{label}_L{level}"
    if done(n): return True
    out = f"{OUT}/ceiling/{label}"
    rc = sh(n, [CEIL, "--ext", npz, "--label", label, "--level", str(level), "--out", out])
    rp = f"{out}/READER_CEILING_L{level}.json"
    if rc != 0 or not os.path.exists(rp): stop(f"{n} rc {rc}"); return False
    mark(n, {"rc": rc, "result": rp, "ts": ts()}); return True


def do_run(label):
    run = label[len("A185_"):]
    d = f"{RUNS}/{label}"
    while not STOP.is_set() and not os.path.exists(f"{d}/PULLED.txt"): time.sleep(60)
    if STOP.is_set(): return
    if not done(f"cfg_{label}"):
        rc = sh(f"cfgexport_{label}", [CFG, run]); mark(f"cfg_{label}", {"rc": rc, "ts": ts()})
        if rc != 0: stop(f"a185_cfg_export {run} rc {rc}"); return
    ce = json.load(open(f"{OUT}/exports/{run}/CFG_EXPORT.json"))
    rr = json.load(open(f"{d}/RUN_RECORD.json"))
    ck, s = ce["evaluated_ckpt"], ce["evaluated_sha256"]
    if sha(f"{d}/train/ckpt_last.pt") != rr["ckpt_sha256"] or ce["trained_sha256"] != rr["ckpt_sha256"] or sha(ck) != s or not ce["PASS"]:
        stop(f"{label} ckpt/export sha mismatch"); return
    inputs_list(label, ck, s, {"trained_ckpt_sha256": rr["ckpt_sha256"], "argv_sha256": rr["argv_sha256"], "dropped_cfg": ce["dropped_cfg"]})
    if not extract(label, ck, s): return
    if not imag(label, ck, s): return
    r1(label, ck, s)
    if STOP.is_set(): return
    ceiling(label, f"{OUT}/anticopy/{label}/ext/WUA_RH_s{SEED(label)}.npz", LEVEL[run])
    log("RUN-DONE", label)


def do_reused_ceilings():
    for label, P in REUSED.items():
        npz = f"{A157}/anticopy/{label}/ext/WUA_RH_s{P}.npz"
        if not os.path.exists(npz): stop(f"reused extraction absent: {npz}"); return
        if not ceiling(label, npz, 2): return


def do_r3():
    # control r3: RH_s0 re-read (reproduces ADD155's RH values); the checkpoint exists already
    if extract("r3", RH0, RH0_SHA): imag("r3", RH0, RH0_SHA)


def beside():
    """own-probe readings (T0, beside, deciding nothing)"""
    n = "own_probe"
    if done(n): return
    c0 = f"{A157}/anticopy/A157_C0R0_s0/ext/WUA_RH_s9019.npz"
    ext = lambda r: f"{OUT}/anticopy/A185_{r}/ext/WUA_RH_s{SEED('A185_' + r)}.npz"
    ext180 = "C:/Users/Admin/v8proof_reads_a180/anticopy/A180_U2_s0/ext/WUA_RH_s%d.npz" % SEED("A180_U2_s0")           # ADD180's U2_s0 extraction (reused arm, dose-curve point)
    u2 = f"{PROBE_DIR}/PROBE180_U2_RH_s0.pt"
    items = [("C0R0_s0|g_b", c0, G_B, 2), ("C0R0_s0|U2", c0, u2, 2), ("U2_s0|g_b", ext180, G_B, 2), ("U2_s0|U2", ext180, u2, 2),
             ("V2D_s0|g_b", ext("V2D_s0"), G_B, 2), ("V2D_s0|U2", ext("V2D_s0"), u2, 2), ("V2Db_s0|g_b", ext("V2Db_s0"), G_B, 2), ("V2Db_s0|U2", ext("V2Db_s0"), u2, 2)]
    args = [OWNP, "--out", f"{OUT}/beside/OWN_PROBE_READ_A185.json"]
    for lab, e, pr, lv in items: args += ["--item", f"{lab}={e}={pr}={lv}"]
    rc = sh(n, args)
    if rc == 0 and os.path.exists(f"{OUT}/beside/OWN_PROBE_READ_A185.json"): mark(n, {"rc": rc, "ts": ts()})
    else: log("BESIDE own-probe read failed rc", rc, "(beside only, no STOP)")


def worker(q):
    while not STOP.is_set():
        with LOCK:
            if not q: return
            t = q.pop(0)
        try: t()
        except Exception as e: stop(f"worker exception {type(e).__name__}: {e}")


def main():
    log("a185 driver start pid", os.getpid(), "lanes", LANES)
    q = [do_r3, do_reused_ceilings] + [(lambda r=r: do_run(r)) for r in ORDER]
    th = [threading.Thread(target=worker, args=(q,)) for _ in range(LANES)]
    [t.start() for t in th]; [t.join() for t in th]
    if STOP.is_set(): log("ended by STOP"); return 3
    try: beside()
    except Exception as e: log("BESIDE exception", type(e).__name__, e)
    open(f"{OUT}/A185_READS_DONE.txt", "w").write(f"{ts()} cfg-check + extract + plain imag + r1 + ceiling (level 2) done for {ORDER}; r3 and the reused-control ceiling (L2) done\n"); log("A185_READS_DONE"); return 0


if __name__ == "__main__":
    sys.exit(main())
