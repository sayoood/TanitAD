#!/usr/bin/env python3
"""a183_chain.py -- card ADD183 (adapter-only warm-up on E1 tokens before the 3,000 steps): 4 arms x 2 phases on the shared RTX A5000 pod. Pattern of a182b_chain.py (flock gpu.lock, PRIORITY_refcv9 yield,
GPU-seconds ledger, smoke projection STOP, selfcheck PASS bound to argv / tree / cache shas); NOT launched by its builder.
Arms (card section 3, order): INTW_s0, CTLrW_s0, INTW_s1, CTLrW_s1.  Each arm = phase 1 (--train-only adapter, 500 steps, lr 3e-4, warmup 50, init = RH_s<b>) then phase 2 (the ADD176 arm's argv, only --init-ckpt
= phase 1's checkpoint and --out changed). The arm's source argv is the pod's ADD176 INT_s<b> / CTLr_s<b> argv (add176/full/argv), read-only.
Steps (done-file each; the first failure writes STOP.txt):
  render      8 argv from the 4 source argv, compared with the shipped dry render (dry/): the differing token set asserted EMPTY; the diff of every unit vs its source asserted to be exactly the allowed set (r4).
  selfcheck   phase 1 of all 4 arms, CPU, nice 10: the trainer's own gate on REAL data incl. the train-only reach probe (r1) and its zero control. PASS record bound to argv / tree / cache sha256.
  smoke       INTW_s0 phase 1 (60 steps) then phase 2 (60 steps, init = the smoke phase-1 checkpoint), under the flock; pace projection; STOP if the projection exceeds the budget.
  per arm     run_<arm>_p1 ; check_<arm>_p1 (the artifact: every non-adapter tensor of the checkpoint is bit-equal to RH_s<b>, every adapter tensor moved) ; selfcheck_<arm>_p2 (CPU, real init = phase 1's
              checkpoint: r3 + the K-B2 lineage clause) ; run_<arm>_p2.   All GPU jobs under flock gpu.lock, yield to PRIORITY_refcv9, resume from ckpt_last.pt, GPU-seconds ledger,
              STOP when realised + projected > 6,500 GPU-s (ADD183 AM1; the card's first line was 5,400).
Modes: --selftest (no pod, no GPU): import only. --check-tree: the tree against expected_tree.json (CPU). --dry DEST --src-dir DIR: write the 8 argv + RENDER_A183.json to DEST (no pod GPU; reads the 4 source
argv from DIR). The pure logic is tested by test_a183_chain.py."""
import argparse, hashlib, json, math, os, subprocess, sys, time, traceback

ROOT = os.environ.get("A183_ROOT", "/workspace/v8proof")
A183 = ROOT + "/a183"
TREE = A183 + "/tree_a183"
RUN = ROOT + "/run_a183"
SRC_ARGV = ROOT + "/add176/full/argv"                       # the pod's ADD176 arm argv: INT_s<b> / CTLr_s<b> (read only)
DRY = A183 + "/dry"
EXPECTED_TREE = A183 + "/code/expected_tree.json"            # {relpath: sha256} of tree_a183 (written on the dev box by mk_expected_tree.py, shipped, compared on the pod)
PY = ROOT + "/venv/bin/python"
LOCK = "/workspace/locks/gpu.lock"
PRIO = "/workspace/locks/PRIORITY_refcv9"
BUDGET_S = 6500.0                              # ADD183 AM1, the PI's go of 2026-12-12 (the card's first line was 5,400)
BASE_SHA = {"0": "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5", "1": "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9"}
CACHE_MANIFEST = {"INT": ROOT + "/add176/cache_int/train/manifest.jsonl", "CTLr": ROOT + "/add176/cache_ctlr/train/manifest.jsonl"}
KEY_FILES = ["stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_train_only.py", "stack/tanitad/models/v8f_mini.py", "stack/tanitad/data/v8f_mini_data.py", "stack/tanitad/data/v8f_dagger.py"]
# (run, new arm, ADD176 source arm, base b, seed)  -- card section 3 order
RUNS = [("INTW_s0", "INTW", "INT", 0, 0), ("CTLrW_s0", "CTLrW", "CTLr", 0, 0), ("INTW_s1", "INTW", "INT", 1, 1), ("CTLrW_s1", "CTLrW", "CTLr", 1, 1)]
RNAMES = [r[0] for r in RUNS]
RSPEC = {r[0]: dict(arm=r[1], src_arm=r[2], base=r[3], seed=r[4]) for r in RUNS}
UNITS = [f"{r}_{p}" for r in RNAMES for p in ("p1", "p2")]            # the GPU units, in order


def unit_run(u):
    return u.rsplit("_", 1)[0]


def unit_ph(u):
    return u.rsplit("_", 1)[1]


SPEC = {u: dict(RSPEC[unit_run(u)], phase=unit_ph(u), run=unit_run(u)) for u in UNITS}
P1 = {"--steps": "500", "--lr": "3e-4", "--warmup": "50"}           # card section 2
P1_APPEND = ["--train-only", "adapter"]
P2_STEPS = 3000
SMOKE_STEPS = 60
SMOKE_RUN = "INTW_s0"
ADAPTER = ["adapter.0.bias", "adapter.0.weight", "adapter.1.bias", "adapter.1.weight"]
LF = chr(10)                                                 # the dry render is written with LF on every OS (a CRLF file differs byte for byte from the pod's)
ALLOWED_FLAGS = {"p1": ["--steps", "--lr", "--warmup", "--out"], "p2": ["--init-ckpt", "--out"]}


def sha_f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def argv_sha(argv):
    return hashlib.sha256(" ".join(argv).encode()).hexdigest()


# ------------------------------------------------------------------ render (pure)
def run_dir(r, root=ROOT):
    return f"{root}/run_a183/runs/{r}"


def p1_ckpt(r, root=ROOT):
    return f"{run_dir(r, root)}/p1/ckpt_last.pt"


def _once(t, flag):
    if t.count(flag) != 1:
        raise ValueError(f"{flag} occurs {t.count(flag)} times in the source argv")
    return t.index(flag) + 1


def render_p1(src, r, root=ROOT):
    """Phase 1 = the arm's argv with --steps 500 --lr 3e-4 --warmup 50, --out the phase-1 folder, and --train-only adapter appended. Init (--init-ckpt = RH_s<b>) is the arm's own."""
    n = list(src)
    assert "--train-only" not in n
    for f, v in P1.items():
        n[_once(n, f)] = v
    n[_once(n, "--out")] = f"{run_dir(r, root)}/p1"
    assert n[_once(n, "--init-ckpt")] == f"{root}/rh/RH_s{RSPEC[r]['base']}/ckpt_last.pt", "phase 1 starts from RH_s<b>"
    return n + P1_APPEND


def render_p2(src, r, root=ROOT):
    """Phase 2 = the arm's argv, only --init-ckpt (= phase 1's checkpoint) and --out changed."""
    n = list(src)
    n[_once(n, "--init-ckpt")] = p1_ckpt(r, root)
    n[_once(n, "--out")] = f"{run_dir(r, root)}/p2"
    return n


def token_diff(a, b):
    """The set of (index, a-token, b-token) at which two argv differ; a length difference is reported as a pseudo token."""
    d = [(k, a[k], b[k]) for k in range(min(len(a), len(b))) if a[k] != b[k]]
    if len(a) != len(b):
        d.append(("len", len(a), len(b)))
    return d


def allowed_diff(u, src, new):
    """r4: the token-diff set of a unit vs its source argv is EXACTLY the allowed one (phase 1: the values after --steps --lr --warmup --out, plus the appended --train-only adapter; phase 2: the values after
    --init-ckpt and --out). Returns the violations (empty = ok)."""
    ph = unit_ph(u)
    want = {src.index(f) + 1 for f in ALLOWED_FLAGS[ph]}
    got = {i for i, _, _ in token_diff(src, new[:len(src)])}
    bad = []
    if got != want:
        bad.append(f"differing token positions {sorted(got)} != allowed {sorted(want)}")
    if ph == "p1":
        if new[len(src):] != P1_APPEND:
            bad.append(f"phase 1 must append exactly {P1_APPEND}: {new[len(src):]}")
    elif len(new) != len(src):
        bad.append("phase 2 changed the argv length")
    return bad


def render_all(src_dir, root=ROOT):
    """({unit: argv}, {run: source argv}) for the 8 units from {src_dir}/{INT|CTLr}_s{b}.argv.json. The source arm of INTW is INT, of CTLrW is CTLr."""
    out, src = {}, {}
    for r in RNAMES:
        s = RSPEC[r]
        d = json.load(open(f"{src_dir}/{s['src_arm']}_s{s['base']}.argv.json"))
        assert d["run"] == f"{s['src_arm']}_s{s['base']}", d["run"]
        a = d["argv"]
        assert a[_once(a, "--seed")] == str(s["seed"]) and a[_once(a, "--steps")] == str(P2_STEPS), (r, "seed / steps of the source argv")
        assert a[_once(a, "--cache-dir")].endswith("/" + ("cache_int" if s["src_arm"] == "INT" else "cache_ctlr")), a[_once(a, "--cache-dir")]
        assert a[_once(a, "--out")] == f"{root}/add176/run/{s['src_arm']}_s{s['base']}/train", a[_once(a, "--out")]
        src[r] = a
        out[f"{r}_p1"], out[f"{r}_p2"] = render_p1(a, r, root), render_p2(a, r, root)
        for ph in ("p1", "p2"):
            bad = allowed_diff(f"{r}_{ph}", a, out[f"{r}_{ph}"])
            if bad:
                raise AssertionError(f"{r}_{ph}: {bad}")
    return out, src


# ------------------------------------------------------------------ judges (pure)
def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def flag_val(argv, f):
    return argv[argv.index(f) + 1]


def judge_selfcheck(u, sc, log, rc, argv, expect_init_sha):
    """Failed conditions of a unit's selfcheck (empty = PASS). expect_init_sha: RH_s<b> for phase 1, phase 1's checkpoint sha256 for phase 2 (r3: the trainer's own read-back compared EVERY tensor)."""
    s, ph, bad = SPEC[u], unit_ph(u), []
    if rc != 0 or "SELFCHECK PASS" not in log:
        bad.append(f"trainer selfcheck rc={rc} / no SELFCHECK PASS line")
    if "PASS" not in str(sc.get("declared_vs_built")).upper():
        bad.append(f"declared_vs_built {str(sc.get('declared_vs_built'))[:200]}")
    lv_ = sc.get("live") or {}
    if lv_.get("pass") is not True:
        bad.append("G-LIVE pass is not True")
    if lv_.get("missing_terms") or lv_.get("unexpected_terms"):
        bad.append(f"G-LIVE terms missing {lv_.get('missing_terms')} unexpected {lv_.get('unexpected_terms')}")
    terms = lv_.get("terms") or {}
    if not terms or not all(finite(v) for v in terms.values()):
        bad.append("G-LIVE: a declared loss term is not finite")
    if lv_.get("control_prior_grad_sum") != 0.0:
        bad.append(f"zero control (frozen prior) reads {lv_.get('control_prior_grad_sum')}, not 0.0")
    ga = (lv_.get("groups_grad") or {}).get("adapter")
    if not (finite(ga) and ga > 0):
        bad.append(f"adapter gradient not non-zero: {ga}")
    lv = sc.get("levers") or {}
    ic = (sc.get("info") or {}).get("init_ckpt") or {}
    if not (ic.get("applied") is True and ic.get("skipped") is None and ic.get("n_mismatch_after_load") == 0 and ic.get("sha256") == expect_init_sha and finite(ic.get("n_tensors")) and ic["n_tensors"] > 0):
        bad.append(f"step 0 != the expected init ({str(expect_init_sha)[:12]}): init_ckpt {json.dumps(ic)[:300]}")
    steps = int(P1["--steps"]) if ph == "p1" else P2_STEPS
    if sc.get("steps_total") != steps:
        bad.append(f"steps_total {sc.get('steps_total')} != {steps}")
    lr = lv.get("lr_schedule") or {}
    want_lr, want_wu = (float(P1["--lr"]), int(P1["--warmup"])) if ph == "p1" else (float(flag_val(argv, "--lr")), int(flag_val(argv, "--warmup")))
    if not (lr.get("lr") == want_lr and lr.get("warmup") == want_wu and lr.get("total") == steps):
        bad.append(f"lr schedule built {lr} != lr {want_lr} warmup {want_wu} total {steps}")
    if lv.get("dagger_p") != float(flag_val(argv, "--dagger-p")) or lv.get("dagger_bank_sha256") != flag_val(argv, "--dagger-bank-sha256"):
        bad.append(f"dagger built p {lv.get('dagger_p')} sha {str(lv.get('dagger_bank_sha256'))[:12]}")
    if lv.get("w_acc") != float(flag_val(argv, "--w-acc")):
        bad.append(f"w_acc built {lv.get('w_acc')} != declared {flag_val(argv, '--w-acc')}")
    kb2 = (((sc.get("info") or {}).get("dagger") or {}).get("kb2")) or {}
    if ph == "p1":
        if kb2.get("via_train_only_parent"):
            bad.append("phase 1 read K-B2 through a lineage hop")
        pr = sc.get("train_only_probe") or {}
        if not (pr.get("pass") is True and pr.get("trainable_equals_want") is True and pr.get("n_trainable") == len(ADAPTER) and pr.get("n_want") == len(ADAPTER)):
            bad.append(f"train_only_probe (r1) not pass / not the adapter: {str(pr)[:300]}")
        if pr.get("adapter_like_grad_zero_or_none") != [] or pr.get("n_other_with_grad") != 0 or pr.get("n_other_weights_changed") != 0 or pr.get("trainable_not_moved") != []:
            bad.append("r1: an adapter gradient is zero, or a non-adapter parameter has a gradient / moved")
        if pr.get("control_nontrainable_grad_sum") != 0.0 or not (finite(pr.get("grad_abs_sum_trainable")) and pr["grad_abs_sum_trainable"] > 0):
            bad.append(f"r1 controls: non-trainable grad sum {pr.get('control_nontrainable_grad_sum')}, trainable {pr.get('grad_abs_sum_trainable')}")
        to = lv.get("train_only") or {}
        if not (to.get("prefix") == "adapter" and to.get("trainable") == ADAPTER and to.get("n_trainable_tensors") == len(ADAPTER) and to.get("optimiser_holds_exactly_trainable") is True):
            bad.append(f"levers.train_only {str(to)[:300]}")
        if lv.get("n_params_trainable") != to.get("n_trainable_params"):
            bad.append("built trainable count differs from levers.train_only")
    else:
        if "train_only_probe" in sc or "train_only" in lv:
            bad.append("phase 2 carries train-only keys (it trains everything)")
        b_sha = BASE_SHA[str(s["base"])]
        if not (kb2.get("via_train_only_parent") is True and kb2.get("parent_sha256") == b_sha and kb2.get("ckpt_sha256") == b_sha):
            bad.append(f"K-B2 lineage: phase 2 must read the bank's generator RH_s{s['base']} through phase 1's checkpoint: {kb2}")
        if ic.get("source_train_only") != "adapter" or ic.get("source_init_sha256") != b_sha:
            bad.append(f"phase-1 checkpoint lineage in init_ckpt: {ic.get('source_train_only')} {str(ic.get('source_init_sha256'))[:12]}")
        if not (finite(lv.get("n_params_trainable")) and lv["n_params_trainable"] > 1_000_000):
            bad.append(f"phase 2 trainable params {lv.get('n_params_trainable')}: it must train the whole model")
    return bad


def compare_state(init_sd, p1_sd, adapter_names=ADAPTER):
    """The artifact form of r1 (pure; tensors may be torch tensors): every non-adapter entry of phase 1's model state equals RH's EXACTLY, every adapter entry differs. -> list of problems."""
    import torch
    bad = []
    if set(init_sd) != set(p1_sd):
        bad.append(f"key sets differ: {sorted(set(init_sd) ^ set(p1_sd))[:6]}")
    moved = sorted(k for k in init_sd if k in p1_sd and not torch.equal(init_sd[k], p1_sd[k]))
    if moved != sorted(adapter_names):
        bad.append(f"tensors that differ from RH: {moved[:12]} (n={len(moved)}), expected exactly {sorted(adapter_names)}")
    return bad


def check_pass_record(u, rec, cur):
    """A unit starts only on a PASS record bound to the CURRENT argv sha256, tree shas, cache manifest sha256 (and, phase 2, the init checkpoint's sha256)."""
    bad = []
    if rec.get("PASS") is not True or rec.get("unit") != u:
        bad.append("record is not a PASS of this unit")
    for k in ["argv_sha256", "tree_manifest_sha256", "tree_key_shas", "cache_manifest_sha256"] + (["init_ckpt_sha256"] if unit_ph(u) == "p2" else []):
        if rec.get(k) is None or rec.get(k) != cur.get(k):
            bad.append(f"{k} differs from the PASS record")
    return bad


def yield_loss():
    """{unit: GPU seconds of its attempts that were stopped for PRIORITY_refcv9}. Those seconds are realised (they count against the line); they are neither a price nor progress."""
    p = RUN + "/YIELD_LOSS.json"
    return json.load(open(p)) if os.path.isfile(p) else {}


def book_yield_loss(name, sec):
    d = yield_loss()
    d[name] = d.get(name, 0.0) + sec
    json.dump(d, open(RUN + "/YIELD_LOSS.json", "w"))


# ------------------------------------------------------------------ pace projection (pure)
def project(ledger, remaining, est, loss=None):
    """Projected GPU-s of the units still to run: per unit the measured GPU-s of a completed unit of the same PHASE, else est[phase] (the smoke's estimate for that phase)."""
    loss = yield_loss() if loss is None else loss
    by_ph = {}
    for n, v in ledger.get("runs", {}).items():
        if v.get("done"):
            x, ph = v["gpu_s"] - loss.get(n, 0.0), SPEC[n]["phase"]
            by_ph[ph] = max(x, est[ph]) if loss.get(n) else x        # a resumed unit may have skipped steps: never priced under the smoke estimate
    out = 0.0
    for n in remaining:
        v = ledger.get("runs", {}).get(n, {})
        if v.get("done"):
            continue
        e = by_ph.get(SPEC[n]["phase"], est[SPEC[n]["phase"]])
        out += max(0.0, e - max(0.0, v.get("gpu_s", 0.0) - loss.get(n, 0.0)))
    return out


def budget_ok(ledger, remaining, est, budget_s=BUDGET_S):
    realised = ledger.get("smoke_s", 0.0) + sum(v.get("gpu_s", 0.0) for v in ledger.get("runs", {}).values())
    proj = project(ledger, remaining, est)
    return (realised + proj) <= budget_s, realised, proj


# ------------------------------------------------------------------ tree / binding
def tree_state():
    exp = json.load(open(EXPECTED_TREE))
    bad = []
    for p, h in exp.items():
        f = f"{TREE}/{p}"
        if not os.path.isfile(f) or sha_f(f) != h:
            bad.append(p)
    man = hashlib.sha256("\n".join(f"{p} {exp[p]}" for p in sorted(exp)).encode()).hexdigest()
    return bad, man, {p: exp[p] for p in KEY_FILES}


def binding_now(u):
    bad, man, keys = tree_state()
    if bad:
        stop(f"tree_a183 differs from its expected tree (tree_b2 + the ADD183 trainer and test): {bad[:5]}")
    cur = {"argv_sha256": argv_sha(argv_of(u)), "tree_manifest_sha256": man, "tree_key_shas": keys, "cache_manifest_sha256": sha_f(CACHE_MANIFEST[SPEC[u]["src_arm"]])}
    if unit_ph(u) == "p2":
        cur["init_ckpt_sha256"] = sha_f(p1_ckpt(SPEC[u]["run"]))
    return cur


# ------------------------------------------------------------------ runtime
def say(m):
    line = time.strftime("%FT%TZ", time.gmtime()) + " " + m
    print(line, flush=True)
    open(RUN + "/logs/chain.log", "a").write(line + "\n")
    open(RUN + "/heartbeat.txt", "w").write(f"{line} pid {os.getpid()}\n")


def stop(why):
    say("ZZ A183 CHAIN STOP ZZ " + why)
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
argv_of = lambda u: json.load(open(f"{RUN}/argv/{u}.argv.json"))["argv"]


def run_cpu(name, args, timeout=3 * 3600):
    with open(f"{RUN}/logs/{name}.log", "w") as fh:
        return subprocess.run(args, env=env_of(True), cwd=TREE + "/stack/scripts", stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout,
                              preexec_fn=lambda: os.nice(10)).returncode


def render():
    bad, man, _ = tree_state()
    if bad:
        stop(f"tree_a183 differs from its expected tree: {bad[:5]}")
    for b in ("0", "1"):
        if sha_f(f"{ROOT}/rh/RH_s{b}/ckpt_last.pt") != BASE_SHA[b]:
            stop(f"pod RH_s{b} checkpoint sha differs from the card's base sha")
    out, _src = render_all(SRC_ARGV)
    dry_rec = json.load(open(DRY + "/RENDER_A183.json"))
    rec = {"tree_manifest_sha256": man, "units": {}}
    os.makedirs(RUN + "/argv", exist_ok=True)
    for u in UNITS:
        dry_ = json.load(open(f"{DRY}/{u}.argv.json"))["argv"]
        diff = token_diff(out[u], dry_)
        if diff or argv_sha(dry_) != dry_rec["units"][u]["argv_sha256"]:
            stop(f"render {u}: argv differs from the shipped dry render at {diff[:6]} (or the dry file differs from RENDER_A183.json)")
        json.dump({"run": unit_run(u), "unit": u, "arm": SPEC[u]["arm"], "argv": out[u]}, open(f"{RUN}/argv/{u}.argv.json", "w"), indent=1)
        rec["units"][u] = {"argv_sha256": argv_sha(out[u]), "differing_tokens_vs_dry": diff}
    json.dump(rec, open(RUN + "/A183_RENDER.json", "w"), indent=1)
    say(f"rendered {len(UNITS)} argv equal to the dry render (differing token set empty); tree manifest {man[:12]}")


def sc_run(u):
    out = f"{RUN}/selfcheck/{u}"
    os.makedirs(out, exist_ok=True)
    a = argv_of(u)
    a[a.index("--out") + 1] = out
    a[a.index("--device") + 1] = "cpu"
    return run_cpu(f"selfcheck_{u}", TRAIN + a + ["--selfcheck-only"])


def selfcheck(u, rc):
    out = f"{RUN}/selfcheck/{u}"
    lg = open(f"{RUN}/logs/selfcheck_{u}.log", errors="replace").read()
    try:
        sc = json.load(open(out + "/selfcheck.json"))
    except Exception as e:
        stop(f"selfcheck {u}: no selfcheck.json ({type(e).__name__}); rc={rc} tail {lg[-300:]!r}")
    cur = binding_now(u)
    expect = BASE_SHA[str(SPEC[u]["base"])] if unit_ph(u) == "p1" else cur["init_ckpt_sha256"]
    bad = judge_selfcheck(u, sc, lg, rc, argv_of(u), expect)
    if bad:
        stop(f"selfcheck {u} FAILED: {bad}")
    json.dump({"unit": u, "PASS": True, "selfcheck_sha256": sha_f(out + "/selfcheck.json"), **cur}, open(out + "/PASS.json", "w"), indent=1)


def selfcheck_p1_all():
    import concurrent.futures as cf
    us = [f"{r}_p1" for r in RNAMES]
    todo = [u for u in us if not os.path.isfile(f"{RUN}/done/selfcheck_{u}.done")]
    if todo:
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            rcs = dict(zip(todo, ex.map(sc_run, todo)))
        for u in todo:
            step(f"selfcheck_{u}", lambda u=u: selfcheck(u, rcs[u]))


def require_pass(u):
    rec = json.load(open(f"{RUN}/selfcheck/{u}/PASS.json"))
    bad = check_pass_record(u, rec, binding_now(u))
    if bad:
        stop(f"unit {u}: no valid PASS record: {bad}")


# ------------------------------------------------------------------ ledger + GPU job
def ledger_load():
    p = RUN + "/GPU_LEDGER.json"
    return json.load(open(p)) if os.path.isfile(p) else {"smoke_s": 0.0, "smoke_est_s": None, "runs": {}}


def ledger_save(L):
    json.dump(L, open(RUN + "/GPU_LEDGER.json", "w"), indent=1)


def post_sharing(msg):
    try:
        open("/workspace/SHARING.md", "a").write(f"- {time.strftime('%FT%TZ', time.gmtime())} v8proof ADD183: {msg}\n")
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
        fcntl.flock(fd, fcntl.LOCK_EX)                     # blocking wait (a LOCK_NB poll lost every handover to the blocking waiters, 2026-12-06); STOP is checked on acquire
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
                        book_yield_loss(name, time.time() - t0)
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
def _pace(D, label):
    rows = [json.loads(x) for x in open(D + "/train_log.jsonl") if x.strip().startswith("{")]
    by = {x["step"]: x for x in rows if "step" in x and "sec" in x}
    if not all(k in by for k in (20, SMOKE_STEPS)):
        stop(f"smoke {label}: logged steps {sorted(by)}")
    return (by[SMOKE_STEPS]["sec"] - by[20]["sec"]) / float(SMOKE_STEPS - 20), by[SMOKE_STEPS]["sec"]


def smoke_argv(a, d, init=None):
    n = list(a)
    n[n.index("--out") + 1] = d
    n[n.index("--steps") + 1] = str(SMOKE_STEPS)
    if init:
        n[n.index("--init-ckpt") + 1] = init
    return n + ["--log-every", "10", "--ckpt-every", "1000"]


def check_p1_artifact(r, ck_path):
    """r1 on the artifact: phase 1's checkpoint vs RH_s<b>: only the adapter tensors differ (compare_state)."""
    import torch
    a = torch.load(f"{ROOT}/rh/RH_s{RSPEC[r]['base']}/ckpt_last.pt", map_location="cpu", weights_only=False)["model"]
    b = torch.load(ck_path, map_location="cpu", weights_only=False)["model"]
    return compare_state(a, b)


def banked_smoke(pace_rec, ledger):
    """AM1: the smoke of the first launch, if it completed both phases. Returns (per-phase GPU-s estimate, problems). The estimate is recomputed from the
    measured pace and startup; it must equal the recorded one and the ledger's, and the ledger must hold exactly the two phases' GPU seconds."""
    bad = []
    ph = (pace_rec or {}).get("phase") or {}
    if sorted(ph) != ["p1", "p2"]:
        return None, [f"banked smoke: phases {sorted(ph)}"]
    for k in ("p1", "p2"):
        for f in ("pace_s_per_step", "startup_s", "gpu_s"):
            v = ph[k].get(f)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                bad.append(f"banked smoke: {k}.{f} = {v!r}")
    if bad:
        return None, bad
    est = {"p1": ph["p1"]["startup_s"] + int(P1["--steps"]) * ph["p1"]["pace_s_per_step"], "p2": ph["p2"]["startup_s"] + P2_STEPS * ph["p2"]["pace_s_per_step"]}
    for k in ("p1", "p2"):
        if abs(est[k] - (pace_rec.get("per_phase_est_s") or {}).get(k, -1.0)) > 1e-6:
            bad.append(f"banked smoke: {k} estimate {est[k]} differs from SMOKE_PACE.json")
        if abs(est[k] - (ledger.get("smoke_est_s") or {}).get(k, -1.0)) > 1e-6:
            bad.append(f"banked smoke: {k} estimate {est[k]} differs from the ledger")
    if abs(ledger.get("smoke_s", 0.0) - ph["p1"]["gpu_s"] - ph["p2"]["gpu_s"]) > 1e-3:
        bad.append(f"banked smoke: ledger smoke_s {ledger.get('smoke_s')} is not the sum of the two phases")
    return est, bad


def smoke():
    require_pass(f"{SMOKE_RUN}_p1")
    D = RUN + "/smoke"
    os.makedirs(D, exist_ok=True)
    L = ledger_load()
    if os.path.isfile(D + "/SMOKE_PACE.json"):               # AM1: both phases completed in the first launch; re-judge, no GPU
        old = json.load(open(D + "/SMOKE_PACE.json"))
        est, problems = banked_smoke(old, L)
        for ph in ("p1", "p2"):
            if "DONE {" not in open(f"{D}/smoke_{ph}.log", errors="replace").read():
                problems.append(f"banked smoke: {ph} log has no DONE line")
        problems += [f"phase-1 artifact: {x}" for x in check_p1_artifact(SMOKE_RUN, D + "/p1/ckpt_last.pt")]
        if problems:
            stop(f"banked smoke refused: {problems}")
        ok, realised, proj = budget_ok(L, UNITS, est)
        say(f"SMOKE re-judged from the first launch (no GPU): projection over all units {realised + proj:.0f} GPU-s (bar {BUDGET_S:.0f})")
        if not ok:
            stop(f"smoke projection {realised + proj:.0f} GPU-s exceeds {BUDGET_S:.0f}")
        rec = {**old, "projected_total_gpu_s": realised + proj, "budget_s": BUDGET_S, "rejudged_under": "ADD183 AM1"}
        open(RUN + "/SMOKE_DONE", "w").write(json.dumps(rec) + "\n")
        for ph in ("p1", "p2"):
            ck = f"{D}/{ph}/ckpt_last.pt"
            if os.path.isfile(ck):
                sz = os.path.getsize(ck)
                os.remove(ck)
                say(f"deleted own temp {ck} ({sz} bytes)")
        return
    res, init2 = {}, None
    for ph in ("p1", "p2"):
        u = f"{SMOKE_RUN}_{ph}"
        d = f"{D}/{ph}"
        n = smoke_argv(argv_of(u), d, init=init2)
        rc, used = gpu_job(f"smoke {u} {SMOKE_STEPS} steps", TRAIN + n, f"{D}/smoke_{ph}.log", lambda el: None)
        L["smoke_s"] = L.get("smoke_s", 0.0) + used
        ledger_save(L)
        lg = open(f"{D}/smoke_{ph}.log", errors="replace").read()
        if rc != 0 or "DONE {" not in lg:
            stop(f"smoke {u} FAILED rc={rc}; tail {lg[-400:]!r}")
        pace, sec60 = _pace(d, u)
        res[ph] = {"pace_s_per_step": pace, "startup_s": max(0.0, used - sec60), "gpu_s": used}
        init2 = d + "/ckpt_last.pt"
        if ph == "p1":
            problems = check_p1_artifact(SMOKE_RUN, init2)
            if problems:
                stop(f"smoke phase-1 artifact check: {problems}")
    est = {"p1": res["p1"]["startup_s"] + int(P1["--steps"]) * res["p1"]["pace_s_per_step"], "p2": res["p2"]["startup_s"] + P2_STEPS * res["p2"]["pace_s_per_step"]}
    L["smoke_est_s"] = est
    ledger_save(L)
    ok, realised, proj = budget_ok(L, UNITS, est)
    rec = {"phase": res, "per_phase_est_s": est, "projected_total_gpu_s": realised + proj, "budget_s": BUDGET_S, "smoke_gpu_s": L["smoke_s"],
           "basis": "every unit priced at the smoke pace of its phase until a unit of that phase has completed"}
    json.dump(rec, open(D + "/SMOKE_PACE.json", "w"), indent=1)
    say(f"SMOKE p1 {res['p1']['pace_s_per_step']:.3f} s/step, p2 {res['p2']['pace_s_per_step']:.3f} s/step; per-arm est {est['p1'] + est['p2']:.0f} s; projection over all units {realised + proj:.0f} GPU-s (bar {BUDGET_S:.0f})")
    if not ok:
        stop(f"smoke projection {realised + proj:.0f} GPU-s exceeds {BUDGET_S:.0f}")
    open(RUN + "/SMOKE_DONE", "w").write(json.dumps(rec) + "\n")
    for ph in ("p1", "p2"):                                  # the smoke checkpoints are own temp (60-step probes of no analysis value): delete by literal path, logged
        ck = f"{D}/{ph}/ckpt_last.pt"
        if os.path.isfile(ck):
            sz = os.path.getsize(ck)
            os.remove(ck)
            say(f"deleted own temp {ck} ({sz} bytes)")


# ------------------------------------------------------------------ runs
def one_run(u):
    D = f"{RUN}/runs/{SPEC[u]['run']}/{SPEC[u]['phase']}"
    require_pass(u)
    L = ledger_load()
    est = L.get("smoke_est_s")
    ok, realised, proj = budget_ok(L, UNITS[UNITS.index(u):], est)
    if not ok:
        stop(f"GPU BUDGET: realised {realised:.0f} s + projected {proj:.0f} s > {BUDGET_S:.0f} s before {u}")
    os.makedirs(D, exist_ok=True)
    prev = L["runs"].get(u, {}).get("gpu_s", 0.0)

    def tick(el):
        L2 = ledger_load()
        L2["runs"][u] = {"gpu_s": prev + el, "done": False}
        ledger_save(L2)
        tot = L2.get("smoke_s", 0.0) + sum(v.get("gpu_s", 0.0) for v in L2["runs"].values())
        return f"realised {tot:.0f} GPU-s > {BUDGET_S:.0f}" if tot > BUDGET_S else None

    rc, used = gpu_job(u, TRAIN + argv_of(u), D + "/train.log", tick)
    L = ledger_load()
    L["runs"][u] = {"gpu_s": prev + used, "done": False}
    ledger_save(L)
    ck = D + "/ckpt_last.pt"
    lg = open(D + "/train.log", errors="replace").read()
    if isinstance(rc, str):
        stop(f"unit {u} {rc}")
    if rc != 0 or not os.path.isfile(ck) or "DONE {" not in lg:
        stop(f"unit {u} FAILED rc={rc}; tail {lg[-300:]!r}")
    L["runs"][u]["done"] = True
    ledger_save(L)
    rec = json.load(open(f"{RUN}/selfcheck/{u}/PASS.json"))
    json.dump({"unit": u, "ckpt": ck, "ckpt_sha256": sha_f(ck), "argv_sha256": rec["argv_sha256"], "gpu_s": round(prev + used), "gpu": "RTX A5000 (pod)"}, open(D + "/RUN_RECORD.json", "w"), indent=1)
    say(f"unit {u} done: {(prev + used) / 60:.1f} GPU-min; ledger total {(L.get('smoke_s', 0) + sum(v['gpu_s'] for v in L['runs'].values())) / 60:.1f} GPU-min")


def check_p1(r):
    probs = check_p1_artifact(r, p1_ckpt(r))
    if probs:
        stop(f"{r} phase-1 artifact check (r1 on the checkpoint): {probs}")
    say(f"{r}: phase-1 checkpoint: only the 4 adapter tensors differ from RH_s{RSPEC[r]['base']}, every other tensor bit-equal")


def main():
    for d in (RUN, RUN + "/done", RUN + "/logs", RUN + "/argv", RUN + "/selfcheck", RUN + "/runs"):
        os.makedirs(d, exist_ok=True)
    if os.path.exists(RUN + "/STOP.txt"):
        print("STOP.txt present; remove it (and fix the cause) before a relaunch")
        sys.exit(1)
    open(RUN + "/chain.pid", "w").write(str(os.getpid()))
    say(f"A183 pod chain start pid {os.getpid()}")
    post_sharing("chain started; stop: touch /workspace/v8proof/run_a183/STOP.txt")
    step("render", render)
    selfcheck_p1_all()
    step("smoke", smoke)
    for r in RNAMES:
        step(f"run_{r}_p1", lambda r=r: one_run(f"{r}_p1"))
        step(f"check_{r}_p1", lambda r=r: check_p1(r))
        step(f"selfcheck_{r}_p2", lambda r=r: selfcheck(f"{r}_p2", sc_run(f"{r}_p2")))
        step(f"run_{r}_p2", lambda r=r: one_run(f"{r}_p2"))
    open(RUN + "/A183_CHAIN.DONE", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
    say("ZZ A183 CHAIN DONE ZZ")


def dry(dest, src_dir):
    """--dry: the 8 argv + RENDER_A183.json, from the source argv files; no pod, no GPU, no tree needed."""
    out, src = render_all(src_dir)
    os.makedirs(dest, exist_ok=True)
    rec = {"source": "ADD176 arm argv (INT_s<b> / CTLr_s<b>)", "p1_flags": P1, "p1_append": P1_APPEND, "units": {}}
    for u in UNITS:
        json.dump({"run": unit_run(u), "unit": u, "arm": SPEC[u]["arm"], "argv": out[u]}, open(f"{dest}/{u}.argv.json", "w", newline=LF), indent=1)
        s = src[unit_run(u)]
        rec["units"][u] = {"argv_sha256": argv_sha(out[u]), "source_argv_sha256": argv_sha(s), "diff_vs_source": [[i, a, b] for i, a, b in token_diff(s, out[u][:len(s)])],
                           "appended": out[u][len(s):]}
    json.dump(rec, open(f"{dest}/RENDER_A183.json", "w", newline=LF), indent=1)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-tree", action="store_true")
    ap.add_argument("--dry", metavar="DEST")
    ap.add_argument("--src-dir")
    A = ap.parse_args()
    if A.selftest:
        print("import ok")
        sys.exit(0)
    if A.check_tree:
        bad, man, _ = tree_state()
        print("tree differs:" if bad else "tree ok", bad[:5], man)
        sys.exit(1 if bad else 0)
    if A.dry:
        r = dry(A.dry, A.src_dir or SRC_ARGV)
        for u in UNITS:
            print(u, r["units"][u]["argv_sha256"][:16], len(r["units"][u]["diff_vs_source"]), r["units"][u]["appended"])
        sys.exit(0)
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        stop("EXCEPTION " + traceback.format_exc()[-600:])
