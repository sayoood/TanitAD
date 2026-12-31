#!/usr/bin/env python3
"""b2_a197_chain.py -- card ADD197 (TRAINCLAMP, PREREG_V8F_PROOF_ADD197.md, frozen) on box 2. Fine-tunes ADD194's DAG_s / FLATDAG_s again with --o-speed-feat-clamp 19.4, nothing else moved.
Per seed s: bank HIER_s (rebuilt by ADD194's builder; sha256 must equal ADD194's) -> [seed 0 only: CTRL_DAG_s0_OFF, no flag, then c1 against ADD194 DAG_s0] -> gate+train DAGC_s -> T1 dump -> bank shards dropped (logged);
then the same for FLAT_s -> FLATDAGC_s. The argv of every fine-tune is ADD194's gated train_argv.txt with only --out and --dagger-bank re-pointed (+ the flag on the DAGC / FLATDAGC arms).
Controls c1-c4, c6 are written as JSON under checks/ (c5 is the reader's). Fail closed: first failure writes STOP.txt. Resumable (state/ done files, finished runs re-verified against their token). End: A197_CHAIN.DONE.
Modes: (none) real run | --dry (print argv, touch nothing) | --preflight (read-only A checks) | --trial (20-step run of the whole path on seed 0 / HIER side under ROOT/trial; shares the real bank) | --controls (re-derive CONTROLS.json)."""
import glob, hashlib, json, os, shutil, subprocess, sys, time

B2 = "D:/tanitad"
ROOT = B2 + "/a197"
MODE = sys.argv[1] if len(sys.argv) > 1 else ""
TRIAL = MODE == "--trial"
W = ROOT + ("/trial" if TRIAL else "")
KIT = ROOT + "/kit"
TREE = ROOT + "/tree"
SRC_TREE = B2 + "/a193/tree"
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
LOG = W + "/chain.log"
SEEDS = [0] if TRIAL else [int(x) for x in os.environ.get("A197_SEEDS", "0 1 2").split()]
CARD = KIT + "/PREREG_V8F_PROOF_ADD197.md"
CARD_SHA = "ec2d9a4e6b9cd98952b7aed512cf386a3cfc6eb2d32bfab72b8ab0a0ec94e527"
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
OWNER = "A197"
BELOW_NORMAL = 0x00004000
T0 = time.time()
A194_CK = [f"{k}_s{s}" for s in (0, 1, 2) for k in ("HIER", "FLAT", "DAG", "FLATDAG")]


def ts():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    line = f"[a197 {ts()}] {msg}"
    print(line, flush=True)
    os.makedirs(W, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(state, last):
    json.dump({"updated": ts(), "state": state, "last": last, "elapsed_s": round(time.time() - T0), "done": sorted(os.listdir(ST)) if os.path.isdir(ST) else []}, open(W + "/STATUS.json", "w"), indent=1)


class Stop(Exception):
    pass


def stop(step, detail):
    log(f"STOP {step}: {detail}")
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


def build_argv(name, s, out):
    """name DAGC | FLATDAGC | CTRL_DAG_OFF. Only --out and --dagger-bank are re-pointed (and --steps in the trial); DAGC/FLATDAGC add the flag."""
    kind = "FLATDAG" if name == "FLATDAGC" else "DAG"
    par = "FLAT" if kind == "FLATDAG" else "HIER"
    base = a194_argv(kind, s)
    argv = list(base)
    for flag, val in (("--out", out), ("--dagger-bank", f"{BANK}/{par}_s{s}")):
        i = argv.index(flag)
        argv[i + 1] = val
    if TRIAL:
        i = argv.index("--steps")
        argv[i + 1] = str(STEPS)
    if name in ("DAGC", "FLATDAGC"):
        argv += ["--o-speed-feat-clamp", CLAMP]
    return argv


def run_name(name, s):
    return f"CTRL_DAG_s{s}_OFF" if name == "CTRL_DAG_OFF" else f"{name}_s{s}"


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


def build_tree():
    if os.path.isdir(TREE):
        return
    part = TREE + ".part"
    if os.path.isdir(part):
        log(f"removing my own half-built {part}")
        shutil.rmtree(part)
    log("copying the a193 tree (read only) to a197/tree")
    shutil.copytree(SRC_TREE, part)
    for p in OVERLAY:
        shutil.copyfile(f"{KIT}/overlay/{p}", f"{part}/{p}")
    os.replace(part, TREE)


def step_A(write=True):
    if done("A") and write:
        return
    if sha(CARD) != CARD_SHA:
        stop("A-CARD", "card sha256 differs")
    for f in ("c_checks.py", "gate_token_a197.py", "overlay/stack/scripts/v8f_mini_train.py", "overlay/stack/tanitad/models/v8f_mini.py"):
        if not os.path.isfile(f"{KIT}/{f}"):
            stop("A-FILES", f"missing {KIT}/{f}")
    for p in OVERLAY:
        if not sha(f"{KIT}/overlay/{p}").startswith(OVERLAY[p][:16]):
            stop("A-FILES", f"shipped overlay {p} differs from the card's sha256")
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
    build_tree()
    rec = tree_check()
    rec["card_sha256"] = CARD_SHA
    wj("c4_tree", rec)
    if not rec["pass"]:
        stop("A-TREE", f"c4: differ {rec['differ'][:3]} missing {rec['missing'][:3]} overlay {rec['overlay']}")
    if not os.path.isfile(GRID) or not sha(GRID).startswith(GRID_PRE) or not os.path.isfile(JOINE):
        stop("A-INPUTS", "eval grid / join")
    rb = ROOT + "/ck_sha_before.json"
    if not os.path.isfile(rb):
        json.dump({a: sha(f"{PRUN}/{a}/ckpt_last.pt") for a in A194_CK}, open(rb, "w"), indent=1)
        log("c6: ADD194 parents' and fine-tunes' checkpoint sha256 recorded")
    mark("A")
    log(f"A ok: card, tree ({rec['files_in_tree']} files; 881 list entries; overlay sha256 as the card), inputs, urban cache manifest")


# ------------------------------------------------------------------ steps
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
    return run([PY, "-I", KIT + "/gate_token_a197.py"] + args, logf, "TOKEN")


def write_lines(p, xs):
    open(p, "w", encoding="utf-8").write("\n".join(xs) + "\n")


def gate_arm(name, s):
    rn, g = run_name(name, s), f"{GATE}/{run_name(name, s)}"
    kind = "FLATDAG" if name == "FLATDAGC" else "DAG"
    par = "FLAT" if kind == "FLATDAG" else "HIER"
    os.makedirs(g, exist_ok=True)
    write_lines(g + "/train_argv.txt", build_argv(name, s, f"{RUN}/{rn}"))
    write_lines(g + "/gate_argv.txt", build_argv(name, s, g + "/out") + ["--selfcheck-only"])
    bsha = open(f"{BANK}/{par}_s{s}/bank_sha256.txt").read().strip()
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
    if (name in ("DAGC", "FLATDAGC")) != ("o_speed_clamp_probe" in sc):
        stop(f"GATE-{rn}", f"o_speed_clamp_probe {'absent' if name != 'CTRL_DAG_OFF' else 'present'} in selfcheck.json")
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


def bank_arm(par, s):
    p, b = f"{PRUN}/{par}_s{s}", f"{BANK}/{par}_s{s}"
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
    theirs = open(f"{PBANK}/{par}_s{s}/bank_sha256.txt").read().strip()
    wj(f"c2_{par}_s{s}", {"parent": f"{par}_s{s}", "rebuilt": mine, "add194": theirs, "pass": mine == theirs})
    if mine != theirs:
        stop(f"BANK-{par}_s{s}", f"c2: rebuilt bank sha256 {mine[:12]} != ADD194's {theirs[:12]}")
    log(f"c2 PASS {par}_s{s}: bank sha256 {mine[:12]} equals ADD194's")


def drop_bank_shards(par, s):
    for f in sorted(glob.glob(f"{BANK}/{par}_s{s}/shard_*.npz")):
        size = os.path.getsize(f)
        os.remove(f)
        with open(ROOT + "/DELETIONS.log", "a") as fh:
            fh.write(f"{ts()}\t{f}\t{size}\tbank shard; bank.json sha256 and PROVENANCE kept; re-creatable from the frozen ADD194 parent\n")
    log(f"seed {s}: bank shards of {par} deleted (logged in DELETIONS.log)")


def c1_ctrl(s=0):
    rn = run_name("CTRL_DAG_OFF", s)
    rc = cc(["c1", f"{PRUN}/DAG_s{s}", f"{RUN}/{rn}", f"{CHK}/c1.json"], CHK + "/c1.log", "C1")
    if rc != 0:
        stop("C1", f"off-identity failed: {open(CHK + '/c1.json').read()[:500] if os.path.isfile(CHK + '/c1.json') else 'no output'}")
    log("c1 PASS: CTRL_DAG_s0_OFF equals ADD194 DAG_s0 (every state_dict tensor torch.equal, loss trace equal)")


def c6():
    before = json.load(open(ROOT + "/ck_sha_before.json"))
    after = {a: sha(f"{PRUN}/{a}/ckpt_last.pt") for a in A194_CK}
    ok = before == after
    wj("c6_checkpoints", {"pass": ok, "n": len(after), "before": before, "after": after})
    if not ok:
        stop("C6", "an ADD194 checkpoint sha256 changed")
    log("c6 PASS: 12 ADD194 checkpoints unchanged")


def controls():
    out, ok = {}, True
    def rj(n):
        p = f"{CHK}/{n}.json"
        return json.load(open(p)) if os.path.isfile(p) else None
    out["c1"] = (rj("c1") or {}).get("pass") is True
    out["c2"] = all((rj(f"c2_{p}_s{s}") or {}).get("pass") is True for p in ("HIER", "FLAT") for s in SEEDS)
    out["c3"] = all((rj(f"c3_{run_name(n, s)}") or {}).get("pass") is True for s in SEEDS for n in ("DAGC", "FLATDAGC")) and (rj("c3_CTRL_DAG_s0_OFF") or {}).get("pass") is True
    out["c4"] = (rj("c4_tree") or {}).get("pass") is True and all(os.path.isfile(f"{GATE}/{run_name(n, s)}/token.json") for s in SEEDS for n in ("DAGC", "FLATDAGC"))
    out["c6"] = (rj("c6_checkpoints") or {}).get("pass") is True
    out["c5"] = "read by read_a197.py (dump windows and clip counts)"
    json.dump(out, open(W + "/CONTROLS.json", "w"), indent=1)
    return out


def trial_extras():
    """The trial's own checks that the checkers can FAIL: c1 positive (ADD194 DAG_s0 against itself), c1 negative (against the 20-step DAGC), c3 crossed."""
    d = W + "/trial_checks"
    os.makedirs(d, exist_ok=True)
    res = {}
    res["c1_positive_self"] = cc(["c1", f"{PRUN}/DAG_s0", f"{PRUN}/DAG_s0", d + "/c1_pos.json"], d + "/c1_pos.log", "T-C1P") == 0
    res["c1_negative_vs_trial_dagc"] = cc(["c1", f"{PRUN}/DAG_s0", f"{RUN}/DAGC_s0", d + "/c1_neg.json"], d + "/c1_neg.log", "T-C1N") != 0
    res["c3_on_refuses_ctrl"] = cc(["c3", f"{RUN}/CTRL_DAG_s0_OFF", d + "/c3_x1.json", "on"], d + "/c3_x1.log", "T-C3X1") != 0
    res["c3_off_refuses_dagc"] = cc(["c3", f"{RUN}/DAGC_s0", d + "/c3_x2.json", "off"], d + "/c3_x2.log", "T-C3X2") != 0
    json.dump(res, open(d + "/trial_checks.json", "w"), indent=1)
    log(f"trial checks (all must be true): {res}")
    if not all(res.values()):
        stop("TRIAL-CHECKS", str(res))


# ------------------------------------------------------------------ main
def main():
    if MODE == "--dry":
        for s in SEEDS:
            for n in ("CTRL_DAG_OFF", "DAGC", "FLATDAGC"):
                if n == "CTRL_DAG_OFF" and s != 0:
                    continue
                print(f"TRAIN {run_name(n, s)}: v8f_mini_train.py " + " ".join(build_argv(n, s, f"{RUN}/{run_name(n, s)}")))
        return 0
    if MODE == "--preflight":
        step_A(write=False)
        return 0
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
    log(f"chain start{' (TRIAL, 20 steps, seed 0, HIER side)' if TRIAL else ''}; seeds {SEEDS}; tree {TREE}; pid {os.getpid()}")
    try:
        step_A()
        if MODE == "--controls":
            print(controls())
            return 0
        for s in SEEDS:
            for par, name in (("HIER", "DAGC"), ("FLAT", "FLATDAGC")):
                if TRIAL and par == "FLAT":
                    continue
                bank_arm(par, s)
                if s == 0 and par == "HIER":                     # the off-identity control first: a failed c1 makes the card INVALID, so find out before the long arms
                    gate_arm("CTRL_DAG_OFF", s); train_arm("CTRL_DAG_OFF", s); c3("CTRL_DAG_OFF", s)
                    if not TRIAL:
                        c1_ctrl(s)
                    log("ARM DONE CTRL_DAG_s0_OFF"); status("RUNNING", "CTRL_DAG_s0_OFF done")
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
        open(W + ("/A197_TRIAL.DONE" if TRIAL else "/A197_CHAIN.DONE"), "w").write(f"done {ts()} controls {json.dumps(c)}\n")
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
