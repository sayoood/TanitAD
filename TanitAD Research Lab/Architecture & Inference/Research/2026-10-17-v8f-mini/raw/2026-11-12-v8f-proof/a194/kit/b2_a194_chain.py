#!/usr/bin/env python3
"""b2_a193_chain.py -- card ADD194 (ROADOUT, PREREG_V8F_PROOF_ADD194.md, frozen) on box 2 (RTX 4060 8 GB). Port of ADD11's chain_hierrep.sh to Windows/Python.
Per seed s in SEEDS: gate+train HIER_s, T1 dump; gate+train FLAT_s, T1 dump; then per parent: its own-state bank, gate+train of its fine-tune (DAG_s from HIER_s, FLATDAG_s from FLAT_s), T1 dump,
and that bank's shards are deleted (ADD194: one bank on disk at a time) (bank.json, PROVENANCE, sha kept; logged). Before the seeds, once: A (card, tree, inputs, the urban-only cache), r1 (harness), r2 (deliberate regression).
Resumable: every finished step leaves a done file in ROOT/state; a run whose summary says done at its step count is skipped after its argv is re-verified against its token.
Fail closed: the first failure writes ROOT/STOP.txt and exits 1. The end writes ROOT/A194_CHAIN.DONE.
Modes: (none) run | --dry (print every argv, touch nothing) | --preflight (A's read-only checks, no write)."""
import glob, hashlib, json, math, os, shutil, subprocess, sys, time

B2 = "D:/tanitad"
ROOT = B2 + "/a194"
KIT = ROOT + "/kit"
TREE = B2 + "/a193/tree"                # N1: 881 files at 3e264bbf (stopperc's 69 members + stack/tanitad, stack/scripts, taniteval code); stopperc/repo lacks taniteval/tools/t1_eval.py
TREE_LIST = B2 + "/a193/kit/tree_a193.tar.sha256list"   # ADD194 reads the a193 tree, unchanged
TREE_MANIFEST = B2 + "/stopperc/tree_manifest.json"
PY = B2 + "/venv/Scripts/python.exe"
CACHE_FULL = B2 + "/cache_full"
CACHE = ROOT + "/cache_urban"
V9 = B2 + "/data/v9"
JOINT = B2 + "/runs/v8f_mini_full/join_train.npz"
P10 = B2 + "/runs/v8f_mini_full/p10/p10_prior.pt"
TRACKS = CACHE_FULL + "/native_tracks.pt"
EVR = TREE + "/TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw"
GRID = EVR + "/eval_grid_windows.json"
JOINE = EVR + "/join_eval141.npz"
REFCK = B2 + "/a193/ref/stopbal_BAL-NULL_s0/ckpt_last.pt"
REFCK_SHA = None                      # filled from ref/REF_SHA256.txt (written by the shipper from the dev-box file)
RUN = ROOT + "/runs"
T1 = ROOT + "/t1"
BANK = ROOT + "/bank"
GATE = ROOT + "/gate"
ST = ROOT + "/state"
LOG = ROOT + "/chain.log"
SEEDS = [int(x) for x in os.environ.get("A194_SEEDS", "0 1 2").split()]
CARD = KIT + "/PREREG_V8F_PROOF_ADD194.md"
CARD_SHA = "3bc2724e41aa1007a6298e5b90769db09d6a7e47c61e1b14485b4f5868eaea26"
COMMIT = "3e264bbf3fa2f6f17bea448de09aa972faaf7725"
PINS = {"stack/scripts/v8f_mini_train.py": "465a7f08078103c4b07c0cb311c096e6602ceda9f32c37669d65f1a7d5180cef",
        "stack/scripts/v8f_t1_eval.py": "61e140edb9da01acbbba4eef81e74bbb68b57e2ff31842e05958759446d97397",
        "stack/scripts/v8f_dagger_queue_tool.py": "a2b70d425c7b2a8b3cbcd5474b5d1eb63c05d330cb130caa0a4eb9d783874ddd",
        "stack/scripts/v8f_dagger_bank.py": "893dd6547b361c34fd2307f9efaf0b9bf822a1476506d3aa65498d7dbba53da3"}
INPUT_PRE = {JOINT: "978f41bf", TRACKS: "1db431f1", P10: "14a062a9"}
V9_MD5 = "83e30bd3791f0767707eade5f4671759"
DAY_MANIFEST_SHA = "a498c7199cb96c1411649790977655c719a15632fa825cbb1ae6a8c33066d3a8"
DAY_SHA = "25f7e8af74e9251f1544fe14f39decd70656eb21ebc30102d80e1dd9fabae8c4"
N_DAY = 2927
GRID_PRE = "659c3b65"
BUDGET_S = 45 * 3600.0
DISK_FLOOR_GIB = 1.0
BUSY = B2 + "/rhacc10k/BOX2_BUSY.txt"
OWNER = "A194"
BELOW_NORMAL = 0x00004000
T0 = time.time()

A = ["--cache-dir", CACHE, "--v9-train", V9 + "/v9_labels_train.npz", "--v9-train-md5", V9_MD5, "--lead-train", V9 + "/lead_train4572.npz",
     "--speed-train", V9 + "/refcv6_speed_max_v8_train.jsonl", "--join-train", JOINT, "--p10", P10, "--kin-mode", "yaw", "--tracks", TRACKS,
     "--batch", "64", "--steps-mult", "4", "--device", "cuda"]        # ADD11's A minus --exclude 540:600 (card: the 60 clips are out of the manifest)


def ts():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    line = f"[a194 {ts()}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(state, last):
    json.dump({"updated": ts(), "state": state, "last": last, "elapsed_s": round(time.time() - T0), "done": sorted(os.listdir(ST)) if os.path.isdir(ST) else []},
              open(ROOT + "/STATUS.json", "w"), indent=1)


class Stop(Exception):
    pass


def stop(step, detail):
    log(f"STOP {step}: {detail}")
    with open(ROOT + "/STOP.txt", "w", encoding="utf-8") as f:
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


def env():
    e = dict(os.environ)
    e.update({"PYTHONPATH": f"{TREE}/stack;{TREE}/taniteval", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
              "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4", "TEMP": B2 + "/tmp", "TMP": B2 + "/tmp",
              "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TREE": TREE})
    e.pop("MSYS_NO_PATHCONV", None)
    return e


def guard(step):
    free = shutil.disk_usage("D:/").free / 2 ** 30
    if free < DISK_FLOOR_GIB:
        stop(step, f"free space on D: {free:.2f} GiB < {DISK_FLOOR_GIB}")
    if time.time() - T0 + ledger_prev() > BUDGET_S:
        stop(step, f"box-2 time above the card's {BUDGET_S / 3600:.0f} h")


def ledger_prev():
    p = ROOT + "/LEDGER.json"
    return float(json.load(open(p)).get("prev_s", 0.0)) if os.path.isfile(p) else 0.0


def run(cmd, logf, step, extra_env=None):
    guard(step)
    e = env()
    if extra_env:
        e.update(extra_env)
    os.makedirs(os.path.dirname(logf), exist_ok=True)
    t = time.time()
    with open(logf, "ab") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=e, cwd=B2, creationflags=BELOW_NORMAL).returncode
    with open(ROOT + "/ATTEMPTS.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "rc": rc, "s": round(time.time() - t, 1), "end": ts()}) + "\n")
    return rc


def vram():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8").stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


# ------------------------------------------------------------------ argv (ADD11 build_argv, box-2 paths)
def build_argv(kind, s, out):
    argv = ["--arm", "M2b", "--seed", str(s), "--grid", "pool4x10"] + (["--o-interface", "cut"] if kind == "FLAT" else []) + ["--out", out] + A
    if kind in ("DAG", "FLATDAG"):
        par = "HIER" if kind == "DAG" else "FLAT"
        bsha = open(f"{BANK}/{par}_s{s}/bank_sha256.txt").read().strip() if os.path.isfile(f"{BANK}/{par}_s{s}/bank_sha256.txt") else "BANK_SHA256"
        argv += ["--init-ckpt", f"{RUN}/{par}_s{s}/ckpt_last.pt", "--steps", "3000", "--lr", "1e-4", "--warmup", "100", "--p-gt-start", "0.2", "--p-gt-end", "0.2", "--ego-perturb-p", "0"]
        if kind == "FLATDAG":
            argv += ["--o-interface", "cut"]
        argv += ["--dagger-p", "0.1", "--dagger-bank", f"{BANK}/{par}_s{s}", "--dagger-bank-sha256", bsha, "--dagger-seed", str(s)]
    return argv


def train_steps(kind):
    return None if kind in ("HIER", "FLAT") else 3000


def summary_ok(out, n):
    p = out + "/summary.json"
    if not (os.path.isfile(p) and os.path.isfile(out + "/ckpt_last.pt")):
        return False
    d = json.load(open(p))
    return d.get("done") is True and (n is None or d.get("steps") == n) and isinstance(d.get("steps"), int)


# ------------------------------------------------------------------ A
def step_A(write=True):
    if done("A2"):
        return
    if sha(CARD) != CARD_SHA:
        stop("A-CARD", "card sha256 differs")
    for f in ("gate_token_a194.py", "r2_regress_gate.py", "hierrep_read.py", "r1_reference.json"):
        if not os.path.isfile(f"{KIT}/{f}"):
            stop("A-FILES", f"missing {KIT}/{f}")
    tm = json.load(open(TREE_MANIFEST))
    if tm.get("commit") != COMMIT:
        stop("A-TREE", f"tree manifest commit {tm.get('commit')}")
    bad = [m for m, h in tm["members"].items() if not os.path.isfile(f"{TREE}/{m}") or sha(f"{TREE}/{m}") != h]
    if bad:
        stop("A-TREE", f"{len(bad)} tree members differ, first {bad[:3]}")
    tl = [l.split("  ", 1) for l in open(TREE_LIST, encoding="utf-8").read().splitlines() if l]
    badl = [p for h, p in tl if not os.path.isfile(f"{TREE}/{p}") or sha(f"{TREE}/{p}") != h]
    if len(tl) != 881 or badl:
        stop("A-TREE", f"tree list: {len(tl)} entries, {len(badl)} differ, first {badl[:3]}")
    for rel, h in PINS.items():
        if sha(f"{TREE}/{rel}") != h:
            stop("A-TREE", f"{rel} differs from its pin")
    if md5(V9 + "/v9_labels_train.npz") != V9_MD5:
        stop("A-INPUTS", "v9 md5")
    for p, pre in INPUT_PRE.items():
        if not sha(p).startswith(pre):
            stop("A-INPUTS", f"{p} sha256 not {pre}")
    if not sha(GRID).startswith(GRID_PRE) or not os.path.isfile(JOINE):
        stop("A-INPUTS", "eval grid / join")
    if not os.path.isfile(REFCK) or sha(REFCK) != open(B2 + "/a193/ref/REF_SHA256.txt").read().split()[0]:
        stop("A-INPUTS", "r1 reference checkpoint absent or its sha256 differs from the shipped one")
    if sha(KIT + "/road/manifest.jsonl") != DAY_MANIFEST_SHA:
        stop("A-CACHE", "shipped urban-only manifest sha256 differs")
    if not write:
        log("preflight A checks pass (nothing written)")
        return
    os.makedirs(CACHE + "/train", exist_ok=True)
    shutil.copyfile(KIT + "/road/manifest.jsonl", CACHE + "/train/manifest.jsonl")
    for f in ("meta.json", "runs.jsonl"):
        shutil.copyfile(f"{CACHE_FULL}/train/{f}", f"{CACHE}/train/{f}")
    for link, target in ((CACHE + "/train/clips", CACHE_FULL + "/train/clips"), (CACHE + "/eval", CACHE_FULL + "/eval")):
        if not os.path.exists(link):
            r = subprocess.run(["cmd", "/c", "mklink", "/J", link.replace("/", "\\"), target.replace("/", "\\")], capture_output=True, text=True, encoding="cp850", errors="replace")
            if r.returncode != 0:
                stop("A-CACHE", f"mklink {link}: {r.stdout} {r.stderr}")
    if sha(CACHE + "/train/manifest.jsonl") != DAY_MANIFEST_SHA:
        stop("A-CACHE", "copied manifest sha256 differs")
    n = len({json.loads(l)["clip"] for l in open(CACHE + "/train/manifest.jsonl", encoding="utf-8") if l.strip()})
    miss = [json.loads(l)["file"] for l in open(CACHE + "/train/manifest.jsonl", encoding="utf-8") if l.strip() and not os.path.isfile(CACHE + "/train/" + json.loads(l)["file"])]
    if n != N_DAY or miss:
        stop("A-CACHE", f"urban-only cache: {n} clips, {len(miss)} clip files not reachable")
    mark("A2")
    log("A ok: card, tree (members + pins), inputs, urban-only cache (2,927 clips reachable through the junction)")


# ------------------------------------------------------------------ helpers
def t1dump(ck, name):
    out, tag = f"{T1}/{name}", f"{name}_m10_causal_heads"
    dd = f"{out}/dump_{tag}"
    if os.path.isfile(out + "/T1_DONE") and len(glob.glob(dd + "/ep*.npz")) == 141:
        log(f"[skip] T1 dump {name}")
        return
    os.makedirs(out + "/ticks", exist_ok=True)
    log(f"T1-kin dump {name}")
    rc = run([PY, f"{TREE}/stack/scripts/v8f_t1_eval.py", "run", "--ckpt", ck, "--tag", tag, "--tracks", TRACKS, "--eval-cache", CACHE_FULL, "--eval-grid", GRID,
              "--eval-join", JOINE, "--out-dir", out, "--replan-steps", "10", "--nav", "deadreckon", "--scene", "logged", "--schedule", "periodic", "--limit", "causal",
              "--dump-ticks", out + "/ticks", "--dump-heads", "--device", "cuda"], out + "/t1.log", f"T1-{name}")
    if rc != 0:
        stop(f"T1-{name}", f"v8f_t1_eval.py rc={rc}")
    n = len(glob.glob(dd + "/ep*.npz"))
    if n != 141 or not os.path.isfile(f"{out}/t1v8f_{tag}.json"):
        stop(f"T1-{name}", f"{n} ep files / result json missing")
    open(out + "/T1_DONE", "w").write(ts())


def tok(args, logf):
    return run([PY, "-I", KIT + "/gate_token_a194.py"] + args, logf, "TOKEN")


def write_lines(p, xs):
    open(p, "w", encoding="utf-8").write("\n".join(xs) + "\n")


def gate_arm(kind, s):
    name, g = f"{kind}_s{s}", f"{GATE}/{kind}_s{s}"
    os.makedirs(g, exist_ok=True)
    write_lines(g + "/train_argv.txt", build_argv(kind, s, f"{RUN}/{name}"))
    write_lines(g + "/gate_argv.txt", build_argv(kind, s, g + "/out") + ["--selfcheck-only"])
    if os.path.isfile(g + "/token.json") and tok(["verify", "--token", g + "/token.json", "--argv-file", g + "/train_argv.txt"], g + "/verify.log") == 0:
        log(f"[skip] gate {name}")
        return
    if os.path.isfile(g + "/token.json"):
        os.remove(g + "/token.json")
    log(f"gate {name} (selfcheck-only)")
    ga = open(g + "/gate_argv.txt", encoding="utf-8").read().split("\n")[:-1]
    rc = run([PY, f"{TREE}/stack/scripts/v8f_mini_train.py"] + ga, g + "/gate.log", f"GATE-{name}")
    txt = open(g + "/gate.log", encoding="utf-8", errors="replace").read()
    if rc != 0 or "SELFCHECK PASS" not in txt:
        first = next((l for l in txt.splitlines() if "ZZDVB" in l or "REFUSED" in l or "Error" in l), "")[:300]
        stop(f"GATE-{name}", f"selfcheck rc={rc}: {first}")
    bargs = []
    if kind in ("DAG", "FLATDAG"):
        bargs = ["--bank-sha256", open(f"{BANK}/{'HIER' if kind == 'DAG' else 'FLAT'}_s{s}/bank_sha256.txt").read().strip()]
    if tok(["make", "--selfcheck", g + "/out/selfcheck.json", "--argv-file", g + "/gate_argv.txt", "--out", g + "/token.json", "--kind", kind,
            "--commit", COMMIT, "--commit-verified", "true"] + bargs, g + "/gate.log") != 0:
        stop(f"GATE-{name}", "token refused: " + open(g + "/gate.log", encoding="utf-8", errors="replace").read()[-400:])
    if tok(["verify", "--token", g + "/token.json", "--argv-file", g + "/train_argv.txt"], g + "/gate.log") != 0:
        stop(f"GATE-{name}", "training argv differs from the gated argv")
    sc = json.load(open(g + "/out/selfcheck.json"))
    json.dump({"steps_total": sc.get("steps_total"), "info": sc.get("info")}, open(g + "/gate_info.json", "w"), indent=1)


def train_arm(kind, s):
    name, g, out = f"{kind}_s{s}", f"{GATE}/{kind}_s{s}", f"{RUN}/{kind}_s{s}"
    n = train_steps(kind) or json.load(open(g + "/gate_info.json"))["steps_total"]
    if summary_ok(out, n):
        if tok(["verify-run", "--token", g + "/token.json", "--argv-json", out + "/argv.json"], g + "/verify.log") != 0:
            stop(f"TRAIN-{name}", "finished run's argv.json differs from the token")
        log(f"[skip] train {name}")
        return
    if tok(["verify", "--token", g + "/token.json", "--argv-file", g + "/train_argv.txt"], g + "/verify.log") != 0:
        stop(f"TRAIN-{name}", "no matching token")
    os.makedirs(out, exist_ok=True)
    ta = open(g + "/train_argv.txt", encoding="utf-8").read().split("\n")[:-1]
    log(f"train {name} ({n} steps; VRAM before {vram()} MiB)")
    rc = run([PY, f"{TREE}/stack/scripts/v8f_mini_train.py"] + ta, out + "/train.log", f"TRAIN-{name}")
    if rc != 0:
        stop(f"TRAIN-{name}", f"trainer rc={rc}")
    if not summary_ok(out, n):
        stop(f"TRAIN-{name}", f"rc 0 but no summary done at step {n}")
    if tok(["verify-run", "--token", g + "/token.json", "--argv-json", out + "/argv.json"], g + "/gate.log") != 0:
        stop(f"TRAIN-{name}", "the trainer's argv.json differs from the gated argv")
    sm = json.load(open(out + "/summary.json"))
    if kind in ("HIER", "FLAT") and (sm.get("n_clips") != N_DAY or sm.get("train_sha256") != DAY_SHA):
        stop(f"TRAIN-{name}", f"c2: n_clips {sm.get('n_clips')} train_sha256 {str(sm.get('train_sha256'))[:12]}")


def bank_arm(k, s):
    p, b = f"{RUN}/{k}_s{s}", f"{BANK}/{k}_s{s}"
    os.makedirs(b, exist_ok=True)
    if all(os.path.isfile(f"{b}/{f}") for f in ("bank.json", "PROVENANCE.json", "bank_sha256.txt")):
        log(f"[skip] bank {k}_s{s}")
        return
    sm = json.load(open(p + "/summary.json"))
    nc, nw = sm.get("n_clips"), sm.get("n_windows")
    if nc != N_DAY or not nw:
        stop(f"BANK-{k}_s{s}", f"parent summary n_clips {nc} n_windows {nw}")
    log(f"bank {k}_s{s} from the frozen parent ({nc} clips, {nw} windows)")
    rc = run([PY, f"{TREE}/stack/scripts/v8f_dagger_queue_tool.py", "bank", "--n-shards", "4", "--out-dir", b, "--", "--ckpt", p + "/ckpt_last.pt", "--m2b-argv", p + "/argv.json",
              "--cache-dir", CACHE, "--tracks", TRACKS, "--join-train", JOINT, "--eval-grid", GRID, "--batch", "32", "--threads", "1", "--device", "cuda",
              "--expect-clips", str(nc), "--expect-windows", str(nw)], b + "/bank_stage.log", f"BANK-{k}_s{s}", {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    if rc != 0 or not (os.path.isfile(b + "/bank.json") and os.path.isfile(b + "/PROVENANCE.json")):
        stop(f"BANK-{k}_s{s}", f"bank tool rc={rc}")
    r = subprocess.run([PY, f"{TREE}/stack/scripts/v8f_dagger_queue_tool.py", "sha", b + "/bank.json"], capture_output=True, text=True, env=env())
    h = r.stdout.strip().split()[-1] if r.stdout.strip() else ""
    if r.returncode != 0 or len(h) != 64:
        stop(f"BANK-{k}_s{s}", "could not hash bank.json")
    open(b + "/bank_sha256.txt", "w").write(h + "\n")


def drop_bank_shards(s, kinds=("HIER", "FLAT")):
    for k in kinds:
        for f in sorted(glob.glob(f"{BANK}/{k}_s{s}/shard_*.npz")):
            size = os.path.getsize(f)
            os.remove(f)
            with open(ROOT + "/DELETIONS.log", "a") as fh:
                fh.write(f"{ts()}\t{f}\t{size}\tbank shard; bank.json sha256 and PROVENANCE kept; re-creatable from the frozen parent\n")
    log(f"seed {s}: bank shards of {'/'.join(kinds)} deleted (logged in DELETIONS.log)")


# ------------------------------------------------------------------ main
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "--dry":
        for s in SEEDS:
            for k in ("HIER", "FLAT", "DAG", "FLATDAG"):
                print(f"TRAIN {k}_s{s}: v8f_mini_train.py " + " ".join(build_argv(k, s, f"{RUN}/{k}_s{s}")))
        return 0
    for d in (ROOT, RUN, T1, BANK, GATE, ST):
        os.makedirs(d, exist_ok=True)
    if mode == "--preflight":
        step_A(write=False)
        return 0
    try:
        fd = os.open(BUSY, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{OWNER} {ts()} pid {os.getpid()}\n".encode())
        os.close(fd)
    except FileExistsError:
        own = open(BUSY).read()
        if not own.startswith(OWNER):
            print(f"box 2 busy: {own}")
            return 1
    if os.path.isfile(ROOT + "/STOP.txt"):
        os.replace(ROOT + "/STOP.txt", ROOT + f"/STOP_{int(time.time())}.txt")
    status("RUNNING", "start")
    log(f"chain start; seeds {SEEDS}; tree {TREE}; pid {os.getpid()}")
    try:
        step_A()
        if not done("r1"):
            t1dump(REFCK, "r1_BAL-NULL_s0")
            rc = run([PY, KIT + "/hierrep_read.py", "r1", "--dump", f"{T1}/r1_BAL-NULL_s0/dump_r1_BAL-NULL_s0_m10_causal_heads", "--ref", KIT + "/r1_reference.json",
                      "--out", ROOT + "/r1_result.json"], LOG, "r1")
            if rc != 0:
                stop("r1", f"harness control rc={rc}: {open(ROOT + '/r1_result.json').read()[:300] if os.path.isfile(ROOT + '/r1_result.json') else ''}")
            mark("r1"); log("r1 PASS")
        if not done("r2"):
            g = GATE + "/r2_regress"
            os.makedirs(g, exist_ok=True)
            rc = run([PY, KIT + "/r2_regress_gate.py"] + build_argv("HIER", 0, g + "/out") + ["--selfcheck-only"], g + "/regress.log", "r2")
            txt = open(g + "/regress.log", encoding="utf-8", errors="replace").read()
            if not (rc != 0 and "ZZDVB-REFUSEDZZ" in txt and "o_interface" in txt):
                stop("r2", f"the deliberately wrong lever was NOT refused (rc={rc})")
            json.dump({"r2_regression": "REFUSED as required", "rc": rc}, open(ROOT + "/r2_regression.json", "w"))
            mark("r2"); log("r2 regression arm refused as required")
        for s in SEEDS:
            for k in ("HIER", "FLAT"):
                gate_arm(k, s); train_arm(k, s); t1dump(f"{RUN}/{k}_s{s}/ckpt_last.pt", f"{k}_s{s}"); log(f"ARM DONE {k}_s{s}"); status("RUNNING", f"{k}_s{s} done")
            for p, k in (("HIER", "DAG"), ("FLAT", "FLATDAG")):   # ADD194: bank one parent, fine-tune its child, drop that bank
                bank_arm(p, s)
                gate_arm(k, s); train_arm(k, s); t1dump(f"{RUN}/{k}_s{s}/ckpt_last.pt", f"{k}_s{s}"); log(f"ARM DONE {k}_s{s}"); status("RUNNING", f"{k}_s{s} done")
                if not done(f"bank_dropped_{p}_s{s}"):
                    drop_bank_shards(s, (p,)); mark(f"bank_dropped_{p}_s{s}")
            log(f"SEED {s} COMPLETE")
        open(ROOT + "/A194_CHAIN.DONE", "w").write(f"done {ts()}\n")
        status("DONE", "all seeds")
        log("CHAIN DONE")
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
