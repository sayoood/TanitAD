#!/usr/bin/env python3
"""a182b_chain.py -- card ADD182 AM1 (a copy of a182_chain.py; only BUDGET_H differs: 3,000 GPU-s) (ACTCONS-U2-LOWDOSE: the level-2 U2 term at two coefficients below the AdamW balance point), 2 runs, on the shared RTX A5000 pod.
Binds: PREREG_V8F_PROOF_ADD182.md (frozen before the ship). Derived from a181_chain.py (ADD181, itself from a180_chain.py) by make_a182.py: the same gate route and the SAME tree
(a180/tree_a180, reused read-only, checked against a180/code/expected_tree.json); the ADD180 U2 probe file PROBE180_U2_RH_s0.pt (sha 03c9abe3...); ONE lever moved, W.
Steps (done-file each; the first failure writes STOP.txt):
  render    2 argv from the pod's CTL_s0 argv (render_add157.py's rule, R0 only), compared with the shipped dry render (dry_add182); differing token set asserted EMPTY.
  selfcheck 2 arms, CPU, nice 10; the ADD180 level-2 conditions; PASS record bound to argv sha256, tree shas, cache manifest sha256, probe sha256.
            Card control: the built W of U2D10_s0 over the built W of U2D30_s0 equals 30 / 10 = 3 (a swapped argv stops the chain).
  smoke     U2D10_s0, 60 steps, under the flock; pace projection; STOP if the projection exceeds the budget.
  run_<r>   card order (U2D10_s0 first), under flock gpu.lock, yield to PRIORITY_refcv9, resume from ckpt_last.pt, GPU-seconds ledger,
            STOP when realised + projected > 3,000 GPU-s (the PI's line for ADD182, raised by AM1 on 2026-12-10).
Modes: --selftest (no pod, no GPU): import only; the pure logic is tested by test_a182_chain.py."""
import argparse, hashlib, json, math, os, subprocess, sys, time, traceback

ROOT = "/workspace/v8proof"
A182 = ROOT + "/a182"
TREE = ROOT + "/a180/tree_a180"               # the ADD180 tree (tree_a157 + the ADD180 files), reused read-only
RUN = ROOT + "/run_a182"
SRC_ARGV = ROOT + "/run/argv"                 # the pod's ADD156 CTL_s<b> argv (same stage-B recipe)
DRY = A182 + "/dry"                            # the shipped dry render (dry_add182) + RENDER_ADD182.json
EXPECTED_TREE = ROOT + "/a180/code/expected_tree.json"   # tree_a180's, reused
CACHE_MANIFEST = ROOT + "/cache_union/train/manifest.jsonl"
PY = ROOT + "/venv/bin/python"
LOCK = "/workspace/locks/gpu.lock"
PRIO = "/workspace/locks/PRIORITY_refcv9"
BUDGET_H = 3000.0 / 3600.0
BASE_SHA = {"0": "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5", "1": "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9",
            "2": "0ba5d78e766b6fd1575937bb0659757ab0b091f4c1bf54835ee81c01ba6064eb"}
# {"probes": {run: sha256}, "w": {run: "<W as rendered>"}, "probe_path": {run: pod path}}; written by the coordinator from actcons180/probe/L1PROBE180_s0.json
# (L1F_s0) and actcons180/probe/U2PROBE180_s0.json (U2_s0, the encoder-response-direction probe) before the ship (card section 2)
_PJ = json.load(open(A182 + "/code/PROBES_ADD182.json")) if os.path.isfile(A182 + "/code/PROBES_ADD182.json") else {"probes": {}, "w": {}, "probe_path": {}}
PROBE, WSTR, PPATH = _PJ["probes"], _PJ["w"], _PJ["probe_path"]
DROP1 = {"--dagger-bank", "--dagger-bank-sha256", "--dagger-seed", "--dagger-bank-readout", "--dagger-bank-kappa", "--wm-aux", "--w-wm-aux"}
KEY_FILES = ["stack/scripts/v8f_mini_train.py", "stack/tanitad/models/act_cons_rh.py", "stack/tanitad/models/act_cons_lvl.py", "stack/tanitad/models/v8f_mini.py",
             "stack/tanitad/models/hjepa.py", "stack/tanitad/data/v8f_mini_data.py", "stack/tanitad/data/v8f_dagger.py", "stack/scripts/v8f_dagger_bank.py",
             "stack/tests/test_v8f_act_cons_rh.py", "stack/tests/test_v8f_act_cons_lvl.py"]
# (name, arm, base, seed, c1, r1, level)  -- the card section 3 run order: the committed lever first
RUNS = [("U2D10_s0", "U2D10", 0, 0, 1, 0, 2), ("U2D30_s0", "U2D30", 0, 0, 1, 0, 2)]
NAMES = [r[0] for r in RUNS]
SPEC = {r[0]: dict(arm=r[1], base=r[2], seed=r[3], c1=bool(r[4]), r1=bool(r[5]), level=r[6]) for r in RUNS}
STEPS = 3000
SMOKE_RUN = "U2D10_s0"
W_RATIO = 3.0                                 # card section 6: W(U2D10_s0) / W(U2D30_s0)
REACH = {1: ("grad_norm_predictor_L1", "grad_norm_act_embed"), 2: ("grad_norm_predictor_L2", "grad_norm_macro_L2", "grad_norm_act_embed")}


def sha_f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def argv_sha(argv):
    return hashlib.sha256(" ".join(argv).encode()).hexdigest()


def probe_key(r):
    return r


def probe_path(r):
    return PPATH[r]


# ------------------------------------------------------------------ render (pure)
def render_arm(r, src, root=ROOT):
    """The argv of run r from the CTL_s0 source argv: render_add157.py's rule, verbatim, plus the act-cons flags; --act-cons-level is DECLARED on both arms (2 is the default)."""
    s = SPEC[r]
    n, i = [], 0
    while i < len(src):
        if src[i] in DROP1:
            i += 2
            continue
        n.append(src[i])
        i += 1
    n[n.index("--dagger-p") + 1] = "0"
    n[n.index("--seed") + 1] = str(s["seed"])
    n[n.index("--out") + 1] = f"{root}/run_a182/runs/{r}/train"
    assert s["base"] == 0 and n[n.index("--init-ckpt") + 1] == f"{root}/rh/RH_s0/ckpt_last.pt", "ADD182 runs base RH_s0 only"
    assert s["r1"] is False and "--wm-rollout-k" not in n, "ADD182 runs R0 only"
    assert s["c1"]
    n += ["--w-act-cons", WSTR[r], "--act-cons-probe", PPATH[r], "--act-cons-probe-sha256", PROBE[r], "--act-cons-level", str(s["level"])]
    assert not (set(n) & DROP1) and n[n.index("--dagger-p") + 1] == "0"
    return n


def token_diff(a, b):
    """The set of (index, a-token, b-token) at which two argv differ; a length difference is reported as a pseudo token."""
    d = [(k, a[k], b[k]) for k in range(min(len(a), len(b))) if a[k] != b[k]]
    if len(a) != len(b):
        d.append(("len", len(a), len(b)))
    return d


# ------------------------------------------------------------------ selfcheck judge (pure)
def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def find_key(o, key):
    """Every value stored under `key` anywhere in a nested dict/list."""
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                out.append(v)
            out += find_key(v, key)
    elif isinstance(o, list):
        for v in o:
            out += find_key(v, key)
    return out


def judge_selfcheck(r, sc, log, rc):
    """AM1 section 3, per arm. Returns the list of failed conditions (empty = PASS)."""
    s, bad = SPEC[r], []
    base_sha = BASE_SHA[str(s["base"])]
    if rc != 0 or "SELFCHECK PASS" not in log:
        bad.append(f"trainer selfcheck rc={rc} / no SELFCHECK PASS line")
    if "PASS" not in str(sc.get("declared_vs_built")).upper():
        bad.append(f"declared_vs_built {str(sc.get('declared_vs_built'))[:200]}")
    lv = sc.get("live") or {}
    if lv.get("pass") is not True:
        bad.append("G-LIVE pass is not True")
    if lv.get("missing_terms") or lv.get("unexpected_terms"):
        bad.append(f"G-LIVE terms missing {lv.get('missing_terms')} unexpected {lv.get('unexpected_terms')}")
    terms = lv.get("terms") or {}
    if not terms or not all(finite(v) for v in terms.values()):
        bad.append("G-LIVE: a declared loss term is not finite: " + str({k: v for k, v in terms.items() if not finite(v)}))
    levers = sc.get("levers") or {}
    if levers.get("dagger_p") != 0:
        bad.append(f"levers.dagger_p = {levers.get('dagger_p')!r}, must be 0")
    if any(v != 0 for v in find_key(levers.get("dagger"), "dagger_p")):
        bad.append("levers.dagger.dagger_p != 0")
    ic = (sc.get("info") or {}).get("init_ckpt") or {}
    if not (ic.get("applied") is True and ic.get("n_mismatch_after_load") == 0 and ic.get("sha256") == base_sha):
        bad.append(f"step 0 != RH_s{s['base']}: init_ckpt {json.dumps(ic)[:300]}")
    wl = levers.get("wm_ladder_readback")
    if s["r1"]:
        k = ((wl or {}).get("built") or {}).get("k")
        if k != [10, 7, 3] or (wl or {}).get("declared", {}).get("wm_rollout_k") != [10, 7, 3]:
            bad.append(f"R1 arm: wm_ladder_readback built k {k}, declared {(wl or {}).get('declared')}")
    else:
        k = ((wl or {}).get("built") or {}).get("k")
        if wl is not None and k != [1, 1, 1]:
            bad.append(f"R0 arm: wm_ladder_readback built k {k}")
    if s["c1"]:
        p = sc.get("act_cons_probe") or {}
        if p.get("pass") is not True or p.get("act_cons") != "on":
            bad.append(f"act_cons_probe not on/pass: {str(p)[:200]}")
        if not (finite(p.get("n_valid")) and p["n_valid"] > 0):
            bad.append(f"act_cons_probe.n_valid {p.get('n_valid')} (must be > 0)")
        if not finite(p.get("term")):
            bad.append("act_cons_probe.term not finite")
        lvl = s["level"]
        for k_ in REACH[lvl]:
            if not (finite(p.get(k_)) and p[k_] > 0):
                bad.append(f"act_cons_probe.{k_} = {p.get(k_)} (must be > 0)")
        other = {k_ for L_, ks in REACH.items() if L_ != lvl for k_ in ks} - set(REACH[lvl])
        if any(k_ in p for k_ in other):
            bad.append(f"act_cons_probe carries reach keys of the other level: {sorted(k_ for k_ in other if k_ in p)}")
        rec_ = sc.get("act_cons") or {}
        if rec_.get("level") != lvl:
            bad.append(f"built act_cons level {rec_.get('level')} != declared {lvl}")
        if lvl == 1 and not (rec_.get("l1_k") == 10 and rec_.get("probe_level") == 1 and levers.get("act_cons_level") == 1
                             and (rec_.get("probe_meta") or {}).get("level") == 1 and rec_.get("reads") == [[6, 1.2], [10, 2.0]]):
            bad.append(f"level-1 record: l1_k {rec_.get('l1_k')} probe_level {rec_.get('probe_level')} levers.act_cons_level {levers.get('act_cons_level')} reads {rec_.get('reads')}")
        if lvl == 2 and not (rec_.get("l2_k") == 5 and "act_cons_level" not in levers and (rec_.get("probe_meta") or {}).get("level") in (None, 2)):
            bad.append(f"level-2 record: l2_k {rec_.get('l2_k')}, levers.act_cons_level present {'act_cons_level' in levers}, probe level {(rec_.get('probe_meta') or {}).get('level')}")
        if p.get("grad_abs_sum_elsewhere") != 0.0:
            bad.append(f"act_cons_probe.grad_abs_sum_elsewhere = {p.get('grad_abs_sum_elsewhere')}")
        if p.get("control_all_invalid_term") != 0.0 or p.get("control_all_invalid_has_graph") is not False:
            bad.append("act_cons_probe all-invalid control is not exactly 0.0 without a graph")
        if levers.get("w_act_cons") != float(WSTR[probe_key(r)]) or levers.get("act_cons_max") != 1.5:
            bad.append(f"levers.w_act_cons {levers.get('w_act_cons')} act_cons_max {levers.get('act_cons_max')}")
        if levers.get("act_cons_probe_sha256") != PROBE[probe_key(r)] or p.get("probe_sha256") != PROBE[probe_key(r)]:
            bad.append("probe sha256 in the selfcheck differs from the card's PROBES_ADD182.json")
        if levers.get("probe_base_sha256") != base_sha:
            bad.append(f"probe base sha {levers.get('probe_base_sha256')} != RH_s{s['base']} {base_sha}")
        if (sc.get("act_cons") or {}).get("probe_base_sha256") != base_sha:
            bad.append("info act_cons record: probe base sha differs")
    else:
        if "act_cons_probe" in sc or "act_cons" in sc or any(str(k_).startswith(("act_cons", "w_act_cons", "probe_base")) for k_ in levers):
            bad.append("C0 arm carries act-cons keys")
    return bad


def check_pass_record(r, rec, cur):
    """A run starts only on a PASS record bound to the CURRENT argv sha256, tree shas, cache manifest sha256 and probe sha256."""
    bad = []
    if rec.get("PASS") is not True or rec.get("run") != r:
        bad.append("record is not a PASS of this run")
    for k in ("argv_sha256", "tree_manifest_sha256", "tree_key_shas", "cache_manifest_sha256", "probe_sha256"):
        # a C0 arm has no probe: its binding is probe_sha256 None in the record AND now (2026-12-06: the
        # unconditional None test refused every C0 run although its PASS record was valid)
        if k == "probe_sha256" and not SPEC[r]["c1"]:
            if k not in rec or rec[k] is not None or cur.get(k) is not None:
                bad.append(f"{k} of a C0 arm must be None in the PASS record and now")
            continue
        if rec.get(k) is None or rec.get(k) != cur.get(k):
            bad.append(f"{k} differs from the PASS record")
    return bad


# ------------------------------------------------------------------ pace projection (pure)
def project(ledger, remaining, smoke_est_s):
    """Projected GPU-s of the runs still to run: per run the measured GPU-s of a completed run of the same class (C1?, R1?), else the smoke estimate (C1R1 pace, a conservative upper bound for the cheaper classes)."""
    by_cls = {}
    for n, v in ledger.get("runs", {}).items():
        if v.get("done"):
            by_cls[(SPEC[n]["c1"], SPEC[n]["r1"])] = v["gpu_s"]
    out = 0.0
    for n in remaining:
        v = ledger.get("runs", {}).get(n, {})
        if v.get("done"):
            continue
        est = by_cls.get((SPEC[n]["c1"], SPEC[n]["r1"]), smoke_est_s)
        out += max(0.0, est - v.get("gpu_s", 0.0))
    return out


def budget_ok(ledger, remaining, smoke_est_s, budget_h=BUDGET_H):
    realised = ledger.get("smoke_s", 0.0) + sum(v.get("gpu_s", 0.0) for v in ledger.get("runs", {}).values())
    proj = project(ledger, remaining, smoke_est_s)
    return (realised + proj) / 3600.0 <= budget_h, realised, proj


# ------------------------------------------------------------------ tree / binding
def tree_state():
    exp = json.load(open(EXPECTED_TREE))
    bad = []
    for p, h in exp.items():
        f = f"{TREE}/{p}"
        if not os.path.isfile(f) or sha_f(f) != h:
            bad.append(p)
    for p in ("stack/tanitad/data/leadspeed.py", "stack/scripts/v8f_wm_aux_export.py"):
        if os.path.exists(f"{TREE}/{p}"):
            bad.append("present: " + p)
    man = hashlib.sha256("\n".join(f"{p} {exp[p]}" for p in sorted(exp)).encode()).hexdigest()
    return bad, man, {p: exp[p] for p in KEY_FILES}


def binding_now(r):
    bad, man, keys = tree_state()
    if bad:
        stop(f"tree_a180 differs from its expected tree (tree_a157 + the ADD180 files): {bad[:5]}")
    return {"argv_sha256": argv_sha(argv_of(r)), "tree_manifest_sha256": man, "tree_key_shas": keys, "cache_manifest_sha256": sha_f(CACHE_MANIFEST),
            "probe_sha256": sha_f(probe_path(r)) if SPEC[r]["c1"] else None}


# ------------------------------------------------------------------ runtime
def say(m):
    line = time.strftime("%FT%TZ", time.gmtime()) + " " + m
    print(line, flush=True)
    open(RUN + "/logs/chain.log", "a").write(line + "\n")
    open(RUN + "/heartbeat.txt", "w").write(f"{line} pid {os.getpid()}\n")


def stop(why):
    say("ZZ A182 CHAIN STOP ZZ " + why)
    open(RUN + "/STOP.txt", "w").write(time.strftime("%FT%TZ", time.gmtime()) + " " + why + "\n")
    sys.exit(1)


def stop_requested():
    return os.path.exists(RUN + "/STOP.txt")


def step(name, fn):
    if os.path.isfile(f"{RUN}/done/{name}.done"):
        say(f"skip {name} (done)")
        return
    say(f"step {name} start")
    fn()
    open(f"{RUN}/done/{name}.done", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
    say(f"step {name} done")


def env_of(cpu):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=":".join([TREE + "/stack", TREE + "/stack/scripts", TREE]))
    if cpu:
        e.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    else:
        e.pop("CUDA_VISIBLE_DEVICES", None)
        e.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    return e


TRAIN = [PY, "-P", TREE + "/stack/scripts/v8f_mini_train.py"]
argv_of = lambda r: json.load(open(f"{RUN}/argv/{r}.argv.json"))["argv"]


def run_cpu(name, args, timeout=3 * 3600):
    with open(f"{RUN}/logs/{name}.log", "w") as fh:
        return subprocess.run(args, env=env_of(True), cwd=TREE + "/stack/scripts", stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout,
                              preexec_fn=lambda: os.nice(10)).returncode


def render():
    bad, man, _ = tree_state()
    if bad:
        stop(f"tree_a180 differs from its expected tree (tree_a157 + the ADD180 files): {bad[:5]}")
    for b in ("0",):
        if sha_f(f"{ROOT}/rh/RH_s{b}/ckpt_last.pt") != BASE_SHA[b]:
            stop(f"pod RH_s{b} checkpoint sha differs from the probe's base sha")
    need = {probe_key(r) for r in NAMES if SPEC[r]["c1"]}
    if not (need <= set(PROBE) and need <= set(WSTR) and need <= set(PPATH)):
        stop(f"PROBES_ADD182.json lacks run keys {sorted(need - (set(PROBE) & set(WSTR) & set(PPATH)))}")
    for k, h in PROBE.items():
        if sha_f(PPATH[k]) != h:
            stop(f"probe of {k} ({PPATH[k]}) sha256 differs from PROBES_ADD182.json")
    dry_rec = json.load(open(DRY + "/RENDER_ADD182.json"))
    rec = {"tree_manifest_sha256": man, "runs": {}}
    os.makedirs(RUN + "/argv", exist_ok=True)
    for r in NAMES:
        src = json.load(open(f"{SRC_ARGV}/CTL_s{min(SPEC[r]['base'], 1)}.argv.json"))["argv"]
        n = render_arm(r, src)
        dry = json.load(open(f"{DRY}/{r}.argv.json"))["argv"]
        diff = token_diff(n, dry)
        # the dry render already carries the pod paths: the allowed differing token set is EMPTY
        if diff or argv_sha(dry) != dry_rec[r]["argv_sha256"]:
            stop(f"render {r}: argv differs from dry_add182 at {diff[:6]} (or the dry file differs from RENDER_ADD182.json)")
        json.dump({"run": r, "arm": SPEC[r]["arm"], "base": f"RH_s{SPEC[r]['base']}", "argv": n}, open(f"{RUN}/argv/{r}.argv.json", "w"), indent=1)
        rec["runs"][r] = {"argv_sha256": argv_sha(n), "differing_tokens_vs_dry": diff}
    json.dump(rec, open(RUN + "/A182_RENDER.json", "w"), indent=1)
    say(f"rendered {len(NAMES)} argv equal to dry_add182 (differing token set empty); tree manifest {man[:12]}")


def w_ratio_bad(w_hi, w_lo):
    """Card section 6: the built W of U2D10_s0 over that of U2D30_s0 must equal 30 / 10 = 3 (relative 1e-4; the rendered strings carry 6 digits)."""
    if not (finite(w_hi) and finite(w_lo)) or w_lo <= 0:
        return f"built W not finite/positive: {w_hi} {w_lo}"
    q = w_hi / w_lo
    return None if abs(q / W_RATIO - 1.0) < 1e-4 else f"built W ratio {q:.6f} != {W_RATIO:.4f}"


def w_ratio_check():
    w = {}
    for r in NAMES:
        sc = json.load(open(f"{RUN}/selfcheck/{r}/selfcheck.json"))
        w[r] = (sc.get("levers") or {}).get("w_act_cons")
    why = w_ratio_bad(w["U2D10_s0"], w["U2D30_s0"])
    if why:
        stop("card control W ratio: " + why)
    say(f"card control W ratio {w['U2D10_s0'] / w['U2D30_s0']:.6f} = 30 / 10")


def sc_run(r):
    out = f"{RUN}/selfcheck/{r}"
    os.makedirs(out, exist_ok=True)
    a = argv_of(r)
    a[a.index("--out") + 1] = out
    a[a.index("--device") + 1] = "cpu"
    return run_cpu(f"selfcheck_{r}", TRAIN + a + ["--selfcheck-only"])


def selfcheck(r, rc):
    out = f"{RUN}/selfcheck/{r}"
    lg = open(f"{RUN}/logs/selfcheck_{r}.log", errors="replace").read()
    try:
        sc = json.load(open(out + "/selfcheck.json"))
    except Exception as e:
        stop(f"selfcheck {r}: no selfcheck.json ({type(e).__name__}); rc={rc} tail {lg[-300:]!r}")
    bad = judge_selfcheck(r, sc, lg, rc)
    if bad:
        stop(f"selfcheck {r} FAILED: {bad}")
    rec = {"run": r, "PASS": True, "selfcheck_sha256": sha_f(out + "/selfcheck.json"), **binding_now(r)}
    json.dump(rec, open(out + "/PASS.json", "w"), indent=1)


def selfcheck_all():
    import concurrent.futures as cf
    todo = [r for r in NAMES if not os.path.isfile(f"{RUN}/done/selfcheck_{r}.done")]
    if todo:
        with cf.ThreadPoolExecutor(max_workers=3) as ex:
            rcs = dict(zip(todo, ex.map(sc_run, todo)))
        for r in todo:
            step(f"selfcheck_{r}", lambda r=r: selfcheck(r, rcs[r]))


def require_pass(r):
    rec = json.load(open(f"{RUN}/selfcheck/{r}/PASS.json"))
    bad = check_pass_record(r, rec, binding_now(r))
    if bad:
        stop(f"run {r}: no valid PASS record: {bad}")


# ------------------------------------------------------------------ ledger + GPU job
def ledger_load():
    p = RUN + "/GPU_LEDGER.json"
    return json.load(open(p)) if os.path.isfile(p) else {"smoke_s": 0.0, "smoke_est_s": None, "runs": {}}


def ledger_save(L):
    json.dump(L, open(RUN + "/GPU_LEDGER.json", "w"), indent=1)


def post_sharing(msg):
    try:
        open("/workspace/SHARING.md", "a").write(f"- {time.strftime('%FT%TZ', time.gmtime())} v8proof ADD182: {msg}\n")
    except OSError:
        pass


def compute_apps():
    o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return [x.strip() for x in o.splitlines() if x.strip()]


def gpu_job(name, args, log, on_tick):
    """Under flock; yields to PRIORITY_refcv9 (SIGTERM, resumes from ckpt_last.pt); returns (rc, gpu_s). on_tick(elapsed_s) may return a reason string to abort."""
    import fcntl, signal
    used = 0.0
    while True:
        while os.path.exists(PRIO):
            say(f"{name}: PRIORITY_refcv9 present, waiting")
            time.sleep(120)
        fd = open(LOCK, "a")
        # blocking wait: a LOCK_NB poll every 15 s lost every handover to the blocking waiters
        # of the other users and starved the smoke for 11.5 h (2026-12-06); STOP is checked on acquire
        fcntl.flock(fd, fcntl.LOCK_EX)
        if stop_requested():
            fcntl.flock(fd, fcntl.LOCK_UN)
            fd.close()
            sys.exit(1)
        try:
            if os.path.exists(PRIO):
                continue
            apps = compute_apps()
            if apps:
                say(f"{name}: lock held but compute apps {apps}; waiting")
                time.sleep(120)
                continue
            t0 = time.time()
            say(f"{name}: GPU start")
            post_sharing(f"{name} GPU start under the flock; yields to PRIORITY_refcv9")
            abort = None
            with open(log, "a") as fh:
                p = subprocess.Popen(args, env=env_of(False), cwd=TREE + "/stack/scripts", stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                yielded = False
                while p.poll() is None:
                    time.sleep(20)
                    why = on_tick(used + time.time() - t0) if not abort else None
                    if stop_requested() or why:
                        abort = why or "STOP.txt present"
                        p.send_signal(signal.SIGTERM)
                        try:
                            p.wait(120)
                        except subprocess.TimeoutExpired:
                            p.kill(); p.wait()
                        break
                    if os.path.exists(PRIO):
                        say(f"{name}: PRIORITY_refcv9 appeared; stopping (resumes from ckpt_last.pt)")
                        p.send_signal(signal.SIGTERM)
                        try:
                            p.wait(120)
                        except subprocess.TimeoutExpired:
                            p.kill(); p.wait()
                        yielded = True
                        open(RUN + "/YIELDS.log", "a").write(f"{time.strftime('%FT%TZ', time.gmtime())} {name} yielded\n")
                        break
            used += time.time() - t0
            post_sharing(f"{name} GPU end rc {p.returncode}, realised {used:.0f} s, flock released")
            if abort:
                return "ABORT:" + abort, used
            if not yielded:
                return p.returncode, used
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            fd.close()


# ------------------------------------------------------------------ smoke
def smoke():
    r = SMOKE_RUN
    require_pass(r)
    D = RUN + "/smoke/" + SMOKE_RUN
    os.makedirs(D, exist_ok=True)
    a = argv_of(r)
    n = list(a)
    n[n.index("--out") + 1] = D + "/train"
    n[n.index("--steps") + 1] = "60"
    n += ["--log-every", "10", "--ckpt-every", "1000"]
    d = [x[0] for x in token_diff(a, n)]
    assert len(d) >= 2, d
    L = ledger_load()

    def tick(el):
        return None

    rc, used = gpu_job(f"smoke {SMOKE_RUN} 60 steps", TRAIN + n, D + "/smoke.log", tick)
    L["smoke_s"] = L.get("smoke_s", 0.0) + used
    ledger_save(L)
    lg = open(D + "/smoke.log", errors="replace").read()
    if rc != 0 or "DONE {" not in lg:
        stop(f"smoke FAILED rc={rc}; tail {lg[-400:]!r}")
    rows = [json.loads(x) for x in open(D + "/train/train_log.jsonl") if x.strip().startswith("{")]
    rows = [x for x in rows if "step" in x and "sec" in x]
    by = {x["step"]: x for x in rows}
    if not all(k in by for k in (20, 60)):
        stop(f"smoke: logged steps {sorted(by)}")
    pace = (by[60]["sec"] - by[20]["sec"]) / 40.0
    ac = [x.get("act_cons") for x in rows]
    if not ac or not all(finite(v) for v in ac) or not any(x.get("act_cons_n", 0) > 0 for x in rows):
        stop(f"smoke: act_cons not logged finite with n > 0: {ac[:6]}")
    startup = max(0.0, used - by[60]["sec"])
    est = startup + STEPS * pace
    L["smoke_est_s"], L["smoke_pace_s_per_step"], L["smoke_startup_s"] = est, pace, startup
    ledger_save(L)
    ok, realised, proj = budget_ok(L, NAMES, est)
    rec = {"pace_s_per_step": pace, "startup_s": startup, "per_run_est_s": est, "projected_runs_gpu_h": (realised + proj) / 3600.0, "budget_h": BUDGET_H,
           "basis": "every run priced at the U2D10 smoke pace until a run of its class has completed", "smoke_gpu_s": used}
    json.dump(rec, open(D + "/SMOKE_PACE.json", "w"), indent=1)
    say(f"SMOKE pace {pace:.3f} s/step, startup {startup:.0f} s, per run {est:.0f} s, projection over all runs {rec['projected_runs_gpu_h']:.2f} GPU-h (bar {BUDGET_H})")
    if not ok:
        stop(f"smoke projection {rec['projected_runs_gpu_h']:.2f} GPU-h exceeds {BUDGET_H}")
    open(RUN + "/SMOKE_DONE", "w").write(json.dumps(rec) + "\n")
    # the smoke checkpoint is own temp (a 60-step probe run of no analysis value): delete by literal path, logged
    ck = D + "/train/ckpt_last.pt"
    if os.path.isfile(ck):
        sz = os.path.getsize(ck)
        os.remove(ck)
        say(f"deleted own temp {ck} ({sz} bytes)")


# ------------------------------------------------------------------ runs
def one_run(r):
    D = f"{RUN}/runs/{r}"
    require_pass(r)
    L = ledger_load()
    est = L.get("smoke_est_s")
    idx = NAMES.index(r)
    ok, realised, proj = budget_ok(L, NAMES[idx:], est)
    if not ok:
        stop(f"GPU BUDGET: realised {realised / 3600:.2f} h + projected {proj / 3600:.2f} h > {BUDGET_H} h before {r}")
    os.makedirs(D + "/train", exist_ok=True)
    prev = L["runs"].get(r, {}).get("gpu_s", 0.0)

    def tick(el):
        L2 = ledger_load()
        L2["runs"][r] = {"gpu_s": prev + el, "done": False}
        ledger_save(L2)
        tot = L2.get("smoke_s", 0.0) + sum(v.get("gpu_s", 0.0) for v in L2["runs"].values())
        return f"realised {tot / 3600:.2f} GPU-h > {BUDGET_H}" if tot / 3600.0 > BUDGET_H else None

    rc, used = gpu_job(r, TRAIN + argv_of(r), D + "/train.log", tick)
    L = ledger_load()
    L["runs"][r] = {"gpu_s": prev + used, "done": False}
    ledger_save(L)
    ck = D + "/train/ckpt_last.pt"
    lg = open(D + "/train.log", errors="replace").read()
    if isinstance(rc, str):
        stop(f"run {r} {rc}")
    if rc != 0 or not os.path.isfile(ck) or "DONE {" not in lg:
        stop(f"run {r} FAILED rc={rc}; tail {lg[-300:]!r}")
    L["runs"][r]["done"] = True
    ledger_save(L)
    rec = json.load(open(f"{RUN}/selfcheck/{r}/PASS.json"))
    json.dump({"run": r, "ckpt": ck, "ckpt_sha256": sha_f(ck), "argv_sha256": rec["argv_sha256"], "gpu_s": round(prev + used), "gpu": "RTX A5000 (pod)"}, open(D + "/RUN_RECORD.json", "w"), indent=1)
    say(f"run {r} done: {(prev + used) / 60:.0f} GPU-min; ledger total {(L.get('smoke_s', 0) + sum(v['gpu_s'] for v in L['runs'].values())) / 3600:.2f} GPU-h")


def main():
    for d in (RUN, RUN + "/done", RUN + "/logs", RUN + "/argv", RUN + "/selfcheck", RUN + "/runs"):
        os.makedirs(d, exist_ok=True)
    if os.path.exists(RUN + "/STOP.txt"):
        print("STOP.txt present; remove it (and fix the cause) before a relaunch")
        sys.exit(1)
    open(RUN + "/chain.pid", "w").write(str(os.getpid()))
    say(f"A182 pod chain start pid {os.getpid()}")
    post_sharing("chain started (plan posted above); stop: touch /workspace/v8proof/run_a182/STOP.txt")
    step("render", render)
    selfcheck_all()
    w_ratio_check()
    step("smoke", smoke)
    for r in NAMES:
        step(f"run_{r}", lambda r=r: one_run(r))
    open(RUN + "/A182_CHAIN.DONE", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
    say("ZZ A182 CHAIN DONE ZZ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    A = ap.parse_args()
    if A.selftest:
        print("import ok")
        sys.exit(0)
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        stop("EXCEPTION " + traceback.format_exc()[-600:])
