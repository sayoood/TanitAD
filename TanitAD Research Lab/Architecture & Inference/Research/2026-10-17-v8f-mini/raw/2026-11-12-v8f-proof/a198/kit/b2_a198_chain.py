#!/usr/bin/env python3
"""b2_a198_chain.py -- card ADD198 (TRAINCLAMP-R, PREREG_V8F_PROOF_ADD198.md, frozen) on box 2: ADD197 repaired, with a replicate arm R and noise floors.
c1 is the CPU code identity measured on the dev box: the chain REFUSES to run unless ROOT/checks/c1_cpu_a198.json (shipped) holds "PASS": true (fail closed).
R = a197's CTRL_DAG_s0_OFF checkpoint (read only, no training here): two T1-kin dumps, R (plain) and R_CLAMP (the a196 tool v8f_t1_eval_ovr.py, --o-speed-feat-clamp 19.4).
Per seed s: bank HIER_s (seed 0 reuses a197's HIER_s0 bank, c2 re-checked against ADD194's sha256; other banks rebuilt by ADD194's builder) -> gate+train DAGC_s -> T1 dump -> bank shards dropped (logged);
then the same for FLAT_s -> FLATDAGC_s. The argv of every fine-tune is ADD194's gated train_argv.txt with only --out and --dagger-bank re-pointed (+ the flag on the DAGC / FLATDAGC arms).
Controls c2-c4, c6 are written as JSON under checks/ (c1 is the shipped CPU file, c5 and c7 are the reader's). Fail closed: first failure writes STOP.txt. Resumable (state/ done files, finished runs re-verified against their token). End: A198_CHAIN.DONE.
Modes: (none) real run | --dry (print argv, touch nothing) | --preflight (read-only A checks + c1 file + R/R_CLAMP argv) | --trial (20-step run of the DAGC path on seed 0 / HIER side under ROOT/trial; no R dumps) | --controls (re-derive CONTROLS.json)."""
import glob, hashlib, json, os, shutil, subprocess, sys, time

B2 = "D:/tanitad"
ROOT = B2 + "/a198"
A197 = B2 + "/a197"
MODE = sys.argv[1] if len(sys.argv) > 1 else ""
TRIAL = MODE == "--trial"
W = ROOT + ("/trial" if TRIAL else "")
KIT = ROOT + "/kit"
TREE = A197 + "/tree"                      # the ADD197 tree (a193 + two overlay files), READ ONLY; c4 re-verified here
TREE193 = B2 + "/a193/tree"                # the tree ADD194/ADD196 dumped under (R and R_CLAMP dumps use it)
TREE_LIST = B2 + "/a193/kit/tree_a193.tar.sha256list"
PY = B2 + "/venv/Scripts/python.exe"
A194 = B2 + "/a194"
PRUN = A194 + "/runs"                       # ADD194 parents and fine-tunes (READ ONLY here)
PBANK = A194 + "/bank"
CACHE = A194 + "/cache_urban"               # the ADD194 urban-only cache (junction + manifest), read only
CACHE_FULL = B2 + "/cache_full"
V9 = B2 + "/data/v9"
JOINT = B2 + "/runs/v8f_mini_full/join_train.npz"
P10 = B2 + "/runs/v8f_mini_full/p10/p10_prior.pt"
TRACKS = CACHE_FULL + "/native_tracks.pt"
EVR = TREE + "/TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw"
GRID = EVR + "/eval_grid_windows.json"
JOINE = EVR + "/join_eval141.npz"
RUN, T1, GATE, ST, CHK = W + "/runs", W + "/t1", W + "/gate", W + "/state", W + "/checks"
BANK = ROOT + "/bank"
A197_HIER0 = A197 + "/bank/HIER_s0"          # ADD197's HIER_s0 bank (c2 PASS), reused; shards dropped after the seed-0 HIER side
R_RUN = A197 + "/runs/CTRL_DAG_s0_OFF"      # R (read only)
OVR = B2 + "/a196/kit/v8f_t1_eval_ovr.py"
OVR_SHA = "3131b0966c81b932fcb1fc93aee09a54a9f47ecca877b1d519c6e5746d409812"
C1_FILE = os.environ.get("A198_C1_FILE_TEST") if (MODE in ("--preflight", "--dry") and os.environ.get("A198_C1_FILE_TEST")) else ROOT + "/checks/c1_cpu_a198.json"   # shipped from the dev box (CPU identity); the chain refuses to run without "PASS": true
LOG = W + "/chain.log"
SEEDS = [0] if TRIAL else [int(x) for x in os.environ.get("A198_SEEDS", "0 1 2").split()]
CARD = KIT + "/PREREG_V8F_PROOF_ADD198.md"
CARD_SHA = "7b9711cc707e2b6c4b8973eefbb1c005b255bb996edc0f58df0822f6b489575a"
COMMIT = "3e264bbf3fa2f6f17bea448de09aa972faaf7725+a197-overlay(v8f_mini_train.py,v8f_mini.py)"
OVERLAY = {"stack/scripts/v8f_mini_train.py": "2f6ec80625d6fa897f657c8f4a73cd13545e536d1a3a19aa1831e3e6d6750478",
           "stack/tanitad/models/v8f_mini.py": "72ace5a4d1693517a7cd0dd4f27d96aa1489afd57124fd02e78a122bdb0a91f5"}
PINS_T1 = {"stack/scripts/v8f_t1_eval.py": "61e140edb9da01acbbba4eef81e74bbb68b57e2ff31842e05958759446d97397"}
INPUT_PRE = {JOINT: "978f41bf", TRACKS: "1db431f1", P10: "14a062a9"}
V9_MD5 = "83e30bd3791f0767707eade5f4671759"
DAY_MANIFEST_SHA = "a498c7199cb96c1411649790977655c719a15632fa825cbb1ae6a8c33066d3a8"
GRID_PRE = "659c3b65"
CLAMP = "19.4"
STEPS = 20 if TRIAL else 3000
BUDGET_S = 45 * 3600.0
DISK_FLOOR_GIB = 1.0
BUSY = B2 + "/rhacc10k/BOX2_BUSY.txt"
OWNER = "A198"
BELOW_NORMAL = 0x00004000
T0 = time.time()
A194_CK = [f"{k}_s{s}" for s in (0, 1, 2) for k in ("HIER", "FLAT", "DAG", "FLATDAG")]


def ts():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    line = f"[a198 {ts()}] {msg}"
    print(line, flush=True)
    if MODE in ("--preflight", "--dry"):
        return
    os.makedirs(W, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(state, last):
    json.dump({"updated": ts(), "state": state, "last": last, "elapsed_s": round(time.time() - T0), "done": sorted(os.listdir(ST)) if os.path.isdir(ST) else []}, open(W + "/STATUS.json", "w"), indent=1)


class Stop(Exception):
    pass


def stop(step, detail):
    log(f"STOP {step}: {detail}")
    if MODE in ("--preflight", "--dry"):
        raise Stop(step)
    with open(W + "/STOP.txt", "w", encoding="utf-8") as f:
        f.write(f"{step}: {detail} ({ts()})\n")
    status("STOPPED", step)
    raise Stop(step)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def done(name):
    return os.path.isfile(f"{ST}/{name}")


def mark(name):
    open(f"{ST}/{name}", "w").write(ts())


def wj(name, obj):
    os.makedirs(CHK, exist_ok=True)
    json.dump(obj, open(f"{CHK}/{name}.json", "w"), indent=1)


def env():
    e = dict(os.environ)
    e.update({"PYTHONPATH": f"{TREE}/stack;{TREE}/taniteval", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
              "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4", "TEMP": B2 + "/tmp", "TMP": B2 + "/tmp",
              "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TREE": TREE})
    e.pop("MSYS_NO_PATHCONV", None)
    return e


def ledger_prev():
    p = ROOT + "/LEDGER.json"
    return float(json.load(open(p)).get("prev_s", 0.0)) if os.path.isfile(p) else 0.0


def guard(step):
    free = shutil.disk_usage("D:/").free / 2 ** 30
    if free < DISK_FLOOR_GIB:
        stop(step, f"free space on D: {free:.2f} GiB < {DISK_FLOOR_GIB}")
    if time.time() - T0 + ledger_prev() > BUDGET_S:
        stop(step, f"box-2 time above {BUDGET_S / 3600:.0f} h")


def run(cmd, logf, step, extra_env=None):
    guard(step)
    e = env()
    if extra_env:
        e.update(extra_env)
    os.makedirs(os.path.dirname(logf), exist_ok=True)
    t = time.time()
    with open(logf, "ab") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=e, cwd=B2, creationflags=BELOW_NORMAL).returncode
    with open(W + "/ATTEMPTS.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "rc": rc, "s": round(time.time() - t, 1), "end": ts()}) + "\n")
    return rc


def vram():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8").stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


# ------------------------------------------------------------------ argv
def a194_argv(kind, s):
    """ADD194's gated train_argv.txt for DAG_s / FLATDAG_s (kind DAG|FLATDAG), one token per line."""
    p = f"{A194}/gate/{kind}_s{s}/train_argv.txt"
    return [x.rstrip("\r\n") for x in open(p, encoding="utf-8") if x.rstrip("\r\n") != ""]


def bank_dir(par, s):
    return A197_HIER0 if (par, s) == ("HIER", 0) else f"{BANK}/{par}_s{s}"


def build_argv(name, s, out):
    """name DAGC | FLATDAGC. Only --out and --dagger-bank are re-pointed (and --steps in the trial); DAGC/FLATDAGC add the flag."""
    kind = "FLATDAG" if name == "FLATDAGC" else "DAG"
    par = "FLAT" if kind == "FLATDAG" else "HIER"
    base = a194_argv(kind, s)
    argv = list(base)
    for flag, val in (("--out", out), ("--dagger-bank", bank_dir(par, s))):
        i = argv.index(flag)
        argv[i + 1] = val
    if TRIAL:
        i = argv.index("--steps")
        argv[i + 1] = str(STEPS)
    if name in ("DAGC", "FLATDAGC"):
        argv += ["--o-speed-feat-clamp", CLAMP]
    return argv


def run_name(name, s):
    return f"{name}_s{s}"


def summary_ok(out, n):
    p = out + "/summary.json"
    if not (os.path.isfile(p) and os.path.isfile(out + "/ckpt_last.pt")):
        return False
    d = json.load(open(p))
    return d.get("done") is True and d.get("steps") == n


# ------------------------------------------------------------------ A: card, tree, inputs
def tree_check():
    """c4: the two overlaid files carry the card's sha256s; every other tree_a193 entry matches its list. Returns the record."""
    tl = [l.split("  ", 1) for l in open(TREE_LIST, encoding="utf-8").read().splitlines() if l]
    rec = {"list_entries": len(tl), "overlay": {}, "differ": [], "missing": []}
    for h, p in tl:
        if p in OVERLAY:
            continue
        fp = f"{TREE}/{p}"
        if not os.path.isfile(fp):
            rec["missing"].append(p)
        elif sha(fp) != h:
            rec["differ"].append(p)
    for p, h in OVERLAY.items():
        got = sha(f"{TREE}/{p}")
        rec["overlay"][p] = {"sha256": got, "pin": h, "ok": got.startswith(h)}
    for p, h in PINS_T1.items():
        rec["overlay"][p] = {"sha256": sha(f"{TREE}/{p}"), "pin": h, "ok": sha(f"{TREE}/{p}") == h}
    rec["files_in_tree"] = sum(len(fs) for _, _, fs in os.walk(TREE))
    rec["pass"] = bool(len(tl) == 881 and not rec["differ"] and not rec["missing"] and all(v["ok"] for v in rec["overlay"].values()))
    return rec


def step_A(write=True):
    if done("A") and write:
        return
    if sha(CARD) != CARD_SHA:
        stop("A-CARD", "card sha256 differs")
    c1_gate()
    for f in ("c_checks.py", "gate_token_a198.py"):
        if not os.path.isfile(f"{KIT}/{f}"):
            stop("A-FILES", f"missing {KIT}/{f}")
    for p in OVERLAY:
        if not sha(f"{TREE}/{p}").startswith(OVERLAY[p][:16]):
            stop("A-FILES", f"overlay file {p} in the reused ADD197 tree differs from the pinned sha256")
    if sha(OVR) != OVR_SHA:
        stop("A-FILES", "a196 v8f_t1_eval_ovr.py sha256 differs from 3131b096")
    if not os.path.isdir(TREE) or not os.path.isdir(TREE193):
        stop("A-TREE", "the ADD197 tree or the a193 tree is missing")
    if not os.path.isfile(R_RUN + "/ckpt_last.pt") or not os.path.isfile(R_RUN + "/summary.json") or not os.path.isfile(R_RUN + "/selfcheck.json"):
        stop("A-R", "CTRL_DAG_s0_OFF (R) checkpoint / summary / selfcheck missing")
    if not (os.path.isfile(A197_HIER0 + "/bank.json") and os.path.isfile(A197_HIER0 + "/bank_sha256.txt")):
        stop("A-BANK", "ADD197 HIER_s0 bank missing")
    if md5(V9 + "/v9_labels_train.npz") != V9_MD5:
        stop("A-INPUTS", "v9 md5")
    for p, pre in INPUT_PRE.items():
        if not sha(p).startswith(pre):
            stop("A-INPUTS", f"{p} sha256 not {pre}")
    if not (os.path.isfile(GRID) or not os.path.isdir(TREE)) or (os.path.isfile(GRID) and not sha(GRID).startswith(GRID_PRE)):
        stop("A-INPUTS", "eval grid")
    if sha(CACHE + "/train/manifest.jsonl") != DAY_MANIFEST_SHA:
        stop("A-CACHE", "ADD194 urban-only manifest sha256 differs")
    for s in (0, 1, 2):
        for k in ("DAG", "FLATDAG"):
            if not os.path.isfile(f"{A194}/gate/{k}_s{s}/train_argv.txt"):
                stop("A-INPUTS", f"ADD194 gated argv for {k}_s{s} missing")
    for a in A194_CK:
        if not os.path.isfile(f"{PRUN}/{a}/ckpt_last.pt"):
            stop("A-INPUTS", f"ADD194 checkpoint {a} missing")
    if not write:
        log("preflight A checks pass (nothing written)")
        return
    for d in (ROOT, RUN, T1, GATE, ST, CHK, BANK, B2 + "/tmp"):
        os.makedirs(d, exist_ok=True)
    rec = tree_check()
    rec["card_sha256"] = CARD_SHA
    wj("c4_tree", rec)
    if not rec["pass"]:
        stop("A-TREE", f"c4: differ {rec['differ'][:3]} missing {rec['missing'][:3]} overlay {rec['overlay']}")
    if not os.path.isfile(GRID) or not sha(GRID).startswith(GRID_PRE) or not os.path.isfile(JOINE):
        stop("A-INPUTS", "eval grid / join")
    rb = ROOT + "/ck_sha_before.json"
    if not os.path.isfile(rb):
        d = {a: sha(f"{PRUN}/{a}/ckpt_last.pt") for a in A194_CK}
        d["R:CTRL_DAG_s0_OFF"] = sha(R_RUN + "/ckpt_last.pt")
        json.dump(d, open(rb, "w"), indent=1)
        log("c6: ADD194 parents' and fine-tunes' and R's checkpoint sha256 recorded")
    mark("A")
    log(f"A ok: card, reused ADD197 tree ({rec['files_in_tree']} files; 881 list entries; overlay sha256 as pinned), inputs, urban cache manifest, c1 file")


# ------------------------------------------------------------------ steps
def t1dump(ck, name, script=None, opts=(), tree=None):
    """script None = the pinned v8f_t1_eval.py of TREE (as ADD197); R / R_CLAMP pass tree=TREE193 (the tree ADD194 / ADD196 dumped under) and R_CLAMP the a196 tool."""
    tree = tree or TREE
    script = script or f"{tree}/stack/scripts/v8f_t1_eval.py"
    out, tag = f"{T1}/{name}", f"{name}_m10_causal_heads"
    dd = f"{out}/dump_{tag}"
    if os.path.isfile(out + "/T1_DONE") and len(glob.glob(dd + "/ep*.npz")) == 141:
        log(f"[skip] T1 dump {name}")
        return
    os.makedirs(out + "/ticks", exist_ok=True)
    log(f"T1-kin dump {name} (script {os.path.basename(script)}, tree {tree}, options {list(opts) or 'none'})")
    rc = run([PY, script, "run", "--ckpt", ck, "--tag", tag, "--tracks", TRACKS, "--eval-cache", CACHE_FULL, "--eval-grid", GRID,
              "--eval-join", JOINE, "--out-dir", out, "--replan-steps", "10", "--nav", "deadreckon", "--scene", "logged", "--schedule", "periodic", "--limit", "causal",
              "--dump-ticks", out + "/ticks", "--dump-heads", "--device", "cuda"] + list(opts), out + "/t1.log", f"T1-{name}",
             {"PYTHONPATH": f"{tree}/stack;{tree}/taniteval", "TREE": tree})
    if rc != 0:
        stop(f"T1-{name}", f"{os.path.basename(script)} rc={rc}")
    n = len(glob.glob(dd + "/ep*.npz"))
    if n != 141 or not os.path.isfile(f"{out}/t1v8f_{tag}.json"):
        stop(f"T1-{name}", f"{n} ep files / result json missing")
    open(out + "/T1_DONE", "w").write(ts())


def tok(args, logf):
    return run([PY, "-I", KIT + "/gate_token_a198.py"] + args, logf, "TOKEN")


def write_lines(p, xs):
    open(p, "w", encoding="utf-8").write("\n".join(xs) + "\n")


def gate_arm(name, s):
    rn, g = run_name(name, s), f"{GATE}/{run_name(name, s)}"
    kind = "FLATDAG" if name == "FLATDAGC" else "DAG"
    par = "FLAT" if kind == "FLATDAG" else "HIER"
    os.makedirs(g, exist_ok=True)
    write_lines(g + "/train_argv.txt", build_argv(name, s, f"{RUN}/{rn}"))
    write_lines(g + "/gate_argv.txt", build_argv(name, s, g + "/out") + ["--selfcheck-only"])
    bsha = open(f"{bank_dir(par, s)}/bank_sha256.txt").read().strip()
    if bsha not in open(g + "/train_argv.txt", encoding="utf-8").read():
        stop(f"GATE-{rn}", "the argv's --dagger-bank-sha256 is not the rebuilt bank's sha256")
    if not TRIAL and os.path.isfile(g + "/token.json") and tok(["verify", "--token", g + "/token.json", "--argv-file", g + "/train_argv.txt"], g + "/verify.log") == 0:
        log(f"[skip] gate {rn}")
        return
    if os.path.isfile(g + "/token.json"):
        os.remove(g + "/token.json")
    if TRIAL and os.path.isfile(g + "/out/selfcheck.json") and "SELFCHECK PASS" in open(g + "/gate.log", encoding="utf-8", errors="replace").read():
        log(f"[skip] trial gate {rn}")
        return
    log(f"gate {rn} (selfcheck-only)")
    ga = open(g + "/gate_argv.txt", encoding="utf-8").read().split("\n")[:-1]
    rc = run([PY, f"{TREE}/stack/scripts/v8f_mini_train.py"] + ga, g + "/gate.log", f"GATE-{rn}")
    txt = open(g + "/gate.log", encoding="utf-8", errors="replace").read()
    if rc != 0 or "SELFCHECK PASS" not in txt:
        first = next((l for l in txt.splitlines() if "ZZDVB" in l or "REFUSED" in l or "Error" in l), "")[:300]
        stop(f"GATE-{rn}", f"selfcheck rc={rc}: {first}")
    sc = json.load(open(g + "/out/selfcheck.json"))
    if "o_speed_clamp_probe" not in sc:
        stop(f"GATE-{rn}", "o_speed_clamp_probe absent in selfcheck.json")
    if TRIAL:
        return
    if tok(["make", "--selfcheck", g + "/out/selfcheck.json", "--argv-file", g + "/gate_argv.txt", "--out", g + "/token.json", "--kind", kind,
            "--commit", COMMIT, "--commit-verified", "false", "--bank-sha256", bsha], g + "/gate.log") != 0:
        stop(f"GATE-{rn}", "token refused: " + open(g + "/gate.log", encoding="utf-8", errors="replace").read()[-400:])
    if tok(["verify", "--token", g + "/token.json", "--argv-file", g + "/train_argv.txt"], g + "/gate.log") != 0:
        stop(f"GATE-{rn}", "training argv differs from the gated argv")


def train_arm(name, s):
    rn, g, out = run_name(name, s), f"{GATE}/{run_name(name, s)}", f"{RUN}/{run_name(name, s)}"
    if summary_ok(out, STEPS):
        if not TRIAL and tok(["verify-run", "--token", g + "/token.json", "--argv-json", out + "/argv.json"], g + "/verify.log") != 0:
            stop(f"TRAIN-{rn}", "finished run's argv.json differs from the token")
        log(f"[skip] train {rn}")
        return
    if not TRIAL and tok(["verify", "--token", g + "/token.json", "--argv-file", g + "/train_argv.txt"], g + "/verify.log") != 0:
        stop(f"TRAIN-{rn}", "no matching token")
    os.makedirs(out, exist_ok=True)
    ta = open(g + "/train_argv.txt", encoding="utf-8").read().split("\n")[:-1]
    log(f"train {rn} ({STEPS} steps; VRAM before {vram()} MiB)")
    rc = run([PY, f"{TREE}/stack/scripts/v8f_mini_train.py"] + ta, out + "/train.log", f"TRAIN-{rn}")
    if rc != 0:
        stop(f"TRAIN-{rn}", f"trainer rc={rc}")
    if not summary_ok(out, STEPS):
        stop(f"TRAIN-{rn}", f"rc 0 but no summary done at step {STEPS}")
    if not TRIAL and tok(["verify-run", "--token", g + "/token.json", "--argv-json", out + "/argv.json"], g + "/gate.log") != 0:
        stop(f"TRAIN-{rn}", "the trainer's argv.json differs from the gated argv")
    shutil.copyfile(g + "/out/selfcheck.json", out + "/selfcheck.json") if not os.path.isfile(out + "/selfcheck.json") else None


def cc(args, logf, step):
    return run([PY, KIT + "/c_checks.py"] + args, logf, step)


def c3(name, s):
    rn = run_name(name, s)
    on = name in ("DAGC", "FLATDAGC")
    rc = cc(["c3", f"{RUN}/{rn}", f"{CHK}/c3_{rn}.json", "on" if on else "off"], CHK + f"/c3_{rn}.log", f"C3-{rn}")
    if rc != 0:
        stop(f"C3-{rn}", f"c3 reach check failed: {open(f'{CHK}/c3_{rn}.json').read()[:400] if os.path.isfile(f'{CHK}/c3_{rn}.json') else 'no output'}")
    log(f"c3 PASS {rn}")


def c3_R():
    """c3 for R (read only): ckpt cfg has no o_speed_feat_clamp, no probe, no totals (c_checks c3 off) + R trained 3,000 steps on ADD194's DAG_s0 argv except --out / --dagger-bank."""
    rc = cc(["c3", R_RUN, f"{CHK}/c3_R.json", "off"], CHK + "/c3_R.log", "C3-R")
    d = json.load(open(f"{CHK}/c3_R.json")) if os.path.isfile(f"{CHK}/c3_R.json") else {}
    ra = json.load(open(R_RUN + "/argv.json"))["argv"]
    ba = a194_argv("DAG", 0)
    def strip(a):
        a = list(a)
        for fl in ("--out", "--dagger-bank"):
            a[a.index(fl) + 1] = "X"
        return a
    d["argv_equal_to_add194_DAG_s0_except_out_bank"] = strip(ra) == strip(ba)
    d["r_summary_done_3000"] = summary_ok(R_RUN, 3000)
    d["pass"] = bool(rc == 0 and d.get("pass") is True and d["argv_equal_to_add194_DAG_s0_except_out_bank"] and d["r_summary_done_3000"])
    wj("c3_R", d)
    if not d["pass"]:
        stop("C3-R", f"R is not a clean flag-off replicate: {json.dumps({k: d.get(k) for k in ('pass', 'cfg_value', 'probe_in_selfcheck', 'argv_equal_to_add194_DAG_s0_except_out_bank', 'r_summary_done_3000')})}")
    log("c3 PASS R (CTRL_DAG_s0_OFF): no o_speed_feat_clamp in cfg, ADD194 DAG_s0 argv, 3000 steps")


def bank_arm(par, s):
    p, b = f"{PRUN}/{par}_s{s}", bank_dir(par, s)
    reused = (par, s) == ("HIER", 0)
    if reused and not (os.path.isfile(b + "/bank.json") and os.path.isfile(b + "/bank_sha256.txt") and os.path.isfile(b + "/PROVENANCE.json")):
        stop(f"BANK-{par}_s{s}", "ADD197 HIER_s0 bank incomplete")
    if reused and not done("bank_dropped_HIER_s0") and len(glob.glob(b + "/shard_*.npz")) != 4:
        stop(f"BANK-{par}_s{s}", "ADD197 HIER_s0 bank shards missing before the seed-0 HIER side is done")
    os.makedirs(b, exist_ok=True)
    if not all(os.path.isfile(f"{b}/{f}") for f in ("bank.json", "PROVENANCE.json", "bank_sha256.txt")):
        sm = json.load(open(p + "/summary.json"))
        nc, nw = sm.get("n_clips"), sm.get("n_windows")
        if nc != 2927 or not nw:
            stop(f"BANK-{par}_s{s}", f"parent summary n_clips {nc} n_windows {nw}")
        log(f"bank {par}_s{s} from the frozen ADD194 parent ({nc} clips, {nw} windows)")
        rc = run([PY, f"{TREE}/stack/scripts/v8f_dagger_queue_tool.py", "bank", "--n-shards", "4", "--out-dir", b, "--", "--ckpt", p + "/ckpt_last.pt", "--m2b-argv", p + "/argv.json",
                  "--cache-dir", CACHE, "--tracks", TRACKS, "--join-train", JOINT, "--eval-grid", GRID, "--batch", "32", "--threads", "1", "--device", "cuda",
                  "--expect-clips", str(nc), "--expect-windows", str(nw)], b + "/bank_stage.log", f"BANK-{par}_s{s}", {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        if rc != 0 or not (os.path.isfile(b + "/bank.json") and os.path.isfile(b + "/PROVENANCE.json")):
            stop(f"BANK-{par}_s{s}", f"bank tool rc={rc}")
        r = subprocess.run([PY, f"{TREE}/stack/scripts/v8f_dagger_queue_tool.py", "sha", b + "/bank.json"], capture_output=True, text=True, env=env())
        h = r.stdout.strip().split()[-1] if r.stdout.strip() else ""
        if r.returncode != 0 or len(h) != 64:
            stop(f"BANK-{par}_s{s}", "could not hash bank.json")
        open(b + "/bank_sha256.txt", "w").write(h + "\n")
    mine = open(b + "/bank_sha256.txt").read().strip()
    if reused:                                           # c2 re-check: recompute bank.json's hash, do not trust the .txt
        r = subprocess.run([PY, f"{TREE}/stack/scripts/v8f_dagger_queue_tool.py", "sha", b + "/bank.json"], capture_output=True, text=True, env=env())
        h = r.stdout.strip().split()[-1] if r.stdout.strip() else ""
        if r.returncode != 0 or h != mine:
            stop(f"BANK-{par}_s{s}", f"c2: recomputed bank.json sha256 {h[:12]} != recorded {mine[:12]}")
    theirs = open(f"{PBANK}/{par}_s{s}/bank_sha256.txt").read().strip()
    wj(f"c2_{par}_s{s}", {"parent": f"{par}_s{s}", "rebuilt": mine, "add194": theirs, "pass": mine == theirs})
    if mine != theirs:
        stop(f"BANK-{par}_s{s}", f"c2: rebuilt bank sha256 {mine[:12]} != ADD194's {theirs[:12]}")
    log(f"c2 PASS {par}_s{s}: bank sha256 {mine[:12]} equals ADD194's")


def drop_bank_shards(par, s):
    for f in sorted(glob.glob(f"{bank_dir(par, s)}/shard_*.npz")):
        size = os.path.getsize(f)
        os.remove(f)
        with open(ROOT + "/DELETIONS.log", "a") as fh:
            fh.write(f"{ts()}\t{f}\t{size}\tbank shard; bank.json sha256 and PROVENANCE kept; re-creatable from the frozen ADD194 parent\n")
    log(f"seed {s}: bank shards of {par} deleted (logged in DELETIONS.log)")


def c1_gate():
    """c1 (ADD198): the CPU identity measured on the dev box and shipped to checks/c1_cpu_a198.json. Fail closed: absent, unreadable or PASS not exactly True => refuse."""
    if not os.path.isfile(C1_FILE):
        stop("C1", f"{C1_FILE} is not shipped; the chain refuses to run (fail closed)")
    try:
        d = json.load(open(C1_FILE, encoding="utf-8"))
    except Exception as ex:
        stop("C1", f"{C1_FILE} unreadable: {ex}")
    if d.get("PASS") is not True:
        stop("C1", f"{C1_FILE} does not hold PASS true (PASS={d.get('PASS')!r})")
    return d


def c1_record():
    d = c1_gate()
    wj("c1_cpu_ref", {"pass": True, "file_sha256": sha(C1_FILE), "identity_equal": (d.get("c1_identity") or {}).get("equal"), "reach_equal": (d.get("c1_reach") or {}).get("equal")})


def c6():
    before = json.load(open(ROOT + "/ck_sha_before.json"))
    after = {a: sha(f"{PRUN}/{a}/ckpt_last.pt") for a in A194_CK}
    after["R:CTRL_DAG_s0_OFF"] = sha(R_RUN + "/ckpt_last.pt")
    ok = before == after
    wj("c6_checkpoints", {"pass": ok, "n": len(after), "before": before, "after": after})
    if not ok:
        stop("C6", "an ADD194 checkpoint sha256 changed")
    log("c6 PASS: 12 ADD194 checkpoints and R unchanged")


def controls():
    out, ok = {}, True
    def rj(n):
        p = f"{CHK}/{n}.json"
        return json.load(open(p)) if os.path.isfile(p) else None
    out["c1"] = (rj("c1_cpu_ref") or {}).get("pass") is True
    out["c2"] = all((rj(f"c2_{p}_s{s}") or {}).get("pass") is True for p in ("HIER", "FLAT") for s in SEEDS)
    out["c3"] = all((rj(f"c3_{run_name(n, s)}") or {}).get("pass") is True for s in SEEDS for n in ("DAGC", "FLATDAGC")) and (rj("c3_R") or {}).get("pass") is True
    out["c4"] = (rj("c4_tree") or {}).get("pass") is True and all(os.path.isfile(f"{GATE}/{run_name(n, s)}/token.json") for s in SEEDS for n in ("DAGC", "FLATDAGC"))
    out["c6"] = (rj("c6_checkpoints") or {}).get("pass") is True
    out["c5"] = "read by read_a198.py (dump windows and clip counts)"
    json.dump(out, open(W + "/CONTROLS.json", "w"), indent=1)
    return out


def trial_extras():
    """The trial's own checks that the checkers can FAIL: c3 crossed (R must not pass c3 on; the 20-step DAGC must not pass c3 off)."""
    d = W + "/trial_checks"
    os.makedirs(d, exist_ok=True)
    res = {}
    res["c3_on_refuses_ctrl"] = cc(["c3", R_RUN, d + "/c3_x1.json", "on"], d + "/c3_x1.log", "T-C3X1") != 0
    res["c3_off_refuses_dagc"] = cc(["c3", f"{RUN}/DAGC_s0", d + "/c3_x2.json", "off"], d + "/c3_x2.log", "T-C3X2") != 0
    json.dump(res, open(d + "/trial_checks.json", "w"), indent=1)
    log(f"trial checks (all must be true): {res}")
    if not all(res.values()):
        stop("TRIAL-CHECKS", str(res))


# ------------------------------------------------------------------ main
def main():
    if MODE in ("--preflight", "--dry"):
        try:
            return main_ro()
        except Stop:
            return 1
    return main_rw()


def main_ro():
    if MODE == "--dry":
        step_A(write=False)
        for s in SEEDS:
            for n in ("DAGC", "FLATDAGC"):
                print(f"TRAIN {run_name(n, s)}: v8f_mini_train.py " + " ".join(build_argv(n, s, f"{RUN}/{run_name(n, s)}")))
        print(f"DUMP R: v8f_t1_eval.py (tree {TREE193}) --ckpt {R_RUN}/ckpt_last.pt")
        print(f"DUMP R_CLAMP: {OVR} (tree {TREE193}) --ckpt {R_RUN}/ckpt_last.pt --o-speed-feat-clamp {CLAMP}")
        return 0
    if MODE == "--preflight":
        step_A(write=False)
        ra = json.load(open(R_RUN + "/argv.json"))["argv"]
        ba = a194_argv("DAG", 0)
        for fl in ("--out", "--dagger-bank"):
            ra[ra.index(fl) + 1] = "X"; ba[ba.index(fl) + 1] = "X"
        print("R argv equals ADD194 DAG_s0 argv except --out/--dagger-bank:", ra == ba)
        return 0 if ra == ba else 1


def main_rw():
    for d in (W, RUN, T1, GATE, ST, CHK):
        os.makedirs(d, exist_ok=True)
    try:
        fd = os.open(BUSY, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{OWNER} {ts()} pid {os.getpid()}\n".encode())
        os.close(fd)
    except FileExistsError:
        own = open(BUSY).read()
        if not own.startswith(OWNER):
            print(f"box 2 busy: {own}")
            return 1
    if os.path.isfile(W + "/STOP.txt"):
        os.replace(W + "/STOP.txt", W + f"/STOP_{int(time.time())}.txt")
    status("RUNNING", "start")
    log(f"chain start{' (TRIAL, 20 steps, seed 0, HIER side, no R dumps)' if TRIAL else ''}; seeds {SEEDS}; tree {TREE}; pid {os.getpid()}")
    try:
        step_A()
        if MODE == "--controls":
            print(controls())
            return 0
        c1_record()
        if not TRIAL:                                        # R first: floors need no training, and a dump failure is found before the long arms
            c3_R()
            t1dump(R_RUN + "/ckpt_last.pt", "R", tree=TREE193); log("ARM DONE R"); status("RUNNING", "R done")
            t1dump(R_RUN + "/ckpt_last.pt", "R_CLAMP", script=OVR, opts=["--o-speed-feat-clamp", CLAMP], tree=TREE193); log("ARM DONE R_CLAMP"); status("RUNNING", "R_CLAMP done")
        for s in SEEDS:
            for par, name in (("HIER", "DAGC"), ("FLAT", "FLATDAGC")):
                if TRIAL and par == "FLAT":
                    continue
                bank_arm(par, s)
                gate_arm(name, s); train_arm(name, s); c3(name, s)
                t1dump(f"{RUN}/{run_name(name, s)}/ckpt_last.pt", run_name(name, s)); log(f"ARM DONE {run_name(name, s)}"); status("RUNNING", f"{run_name(name, s)} done")
                if not TRIAL and not done(f"bank_dropped_{par}_s{s}"):
                    drop_bank_shards(par, s); mark(f"bank_dropped_{par}_s{s}")
            log(f"SEED {s} COMPLETE")
        if TRIAL:
            trial_extras()
        c6()
        c = controls()
        log(f"controls: {c}")
        open(W + ("/A198_TRIAL.DONE" if TRIAL else "/A198_CHAIN.DONE"), "w").write(f"done {ts()} controls {json.dumps(c)}\n")
        status("DONE", "all seeds")
        log("CHAIN DONE" if not TRIAL else "TRIAL DONE")
        return 0
    except Stop:
        return 1
    except Exception as ex:
        import traceback
        try:
            stop("EXCEPTION", f"{type(ex).__name__}: {ex} | {traceback.format_exc()[-600:]}")
        except Stop:
            return 1
    finally:
        prev = ledger_prev() + (time.time() - T0)
        json.dump({"prev_s": prev, "updated": ts()}, open(ROOT + "/LEDGER.json", "w"))
        try:
            if open(BUSY).read().startswith(OWNER):
                os.remove(BUSY)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
