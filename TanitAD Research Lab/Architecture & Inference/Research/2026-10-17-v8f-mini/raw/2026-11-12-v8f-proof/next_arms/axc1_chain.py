#!/usr/bin/env python3
"""axc1_chain.py -- ADD177 arm AXC1 (the auxiliary on context-1 rollouts), two runs (AXC1_s0, AXC1_s1), on the shared A5000 pod.
Pattern of next_arms/axrk4_chain.py. Frozen card: PREREG_V8F_PROOF_ADD177.md (sha256 3af6e663...).
Argv = AXRK4's argv token for token, plus exactly: --out (the run folder) and two tokens appended at the end, `--wm-aux-ctx 1` (card section 3).
Code = /workspace/v8proof/tree_c1 (tree_b2 + the two-file patch of the card's section 3).

Steps (done-file each; the first failure writes STOP.txt): render -> selfcheck (CPU, nice 10, per run, writes PASS.json binding argv sha256 + tree sha list)
  -> run x2 (GPU, flock, PRIORITY_refcv9 yield, SHARING.md posts, resume from ckpt_last.pt; stops of card section 6) -> export (i1 strip).
Modes:
  --render-only --src-dir D --out-dir O   pure render + token-diff audit, no pod, no GPU
  --selfcheck-only                        render + the two CPU selfchecks (+ the p1' read of AXRK4_s0's argv at ctx 0), no GPU step; writes AXC1_SELFCHECK_ONLY.DONE
  (default)                               the full chain
"""
import argparse, hashlib, json, os, subprocess, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--render-only", action="store_true")
ap.add_argument("--selfcheck-only", action="store_true")
ap.add_argument("--src-dir", default="/workspace/v8proof/run_axrk4/argv")
ap.add_argument("--out-dir", default=None)
ap.add_argument("--root", default="/workspace/v8proof")
ap.add_argument("--budget-h", type=float, default=1.5)
ap.add_argument("--sc-workers", type=int, default=2)
ap.add_argument("--no-p1", action="store_true", help="skip the p1' selfcheck of AXRK4_s0's argv at --wm-aux-ctx 0")
A = ap.parse_args()

ROOT = A.root
TREE = ROOT + "/tree_c1"
RUN = ROOT + "/run_axc1"
OLD = ROOT + "/run_axrk4"
PY = ROOT + "/venv/bin/python"
LOCK = "/workspace/locks/gpu.lock"
PRIO = "/workspace/locks/PRIORITY_refcv9"
SHARING = "/workspace/SHARING.md"
W4 = 22.01                                       # AXRK4's weight, card section 3 (4 x W, W = 5.503)
W4S = "22.01"
RUNS = ["AXC1_s0", "AXC1_s1"]
SRC_OF = {"AXC1_s0": "AXRK4_s0", "AXC1_s1": "AXRK4_s1"}
PATCHED = ["stack/scripts/v8f_mini_train.py", "stack/tanitad/models/v8f_mini.py", "stack/tanitad/models/hjepa.py", "stack/tanitad/data/v8f_mini_data.py",
           "stack/scripts/v8f_wm_aux_export.py", "stack/tanitad/data/leadspeed.py"]
# the two patched files of tree_c1 (anticopy/b2/tree_c1_BUILD_NOTE.md); the other four must equal the shas AXRK4_s0's PASS.json bound
C1_SHAS = {"stack/scripts/v8f_mini_train.py": "e9adbb4e9a2fd6d097d80a9ec84a43b2fdb776c8cfbde02db228842f19cf1997", "stack/tanitad/models/v8f_mini.py": "64c76f0d18bfc522638849af51f096c09468075b602e41cabdb352324f297cdb"}
CDB_PIN = ROOT + "/tree_cdb_pin/stack"
CDB_V8F_SHA = "388f453a752d9c0cf20f04838d6c63d03ee7a9c0a7511401433d205bd91c9dd3"
STEP_S_MAX, GPU_S_MAX_S0 = 0.60, 2400.0          # card section 6 stop (2)
OUT = A.out_dir or (RUN + "/argv")
DONE = RUN + "/done"


def sha_f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def render_one(r, src_dir, out_dir, run_dir):
    s = SRC_OF[r]
    b = r[-1]
    src = json.load(open(f"{src_dir}/{s}.argv.json"))["argv"]
    n = list(src)
    j = n.index("--out")
    n[j + 1] = f"{run_dir}/runs/{r}/train"
    assert "--wm-aux-ctx" not in src
    n += ["--wm-aux-ctx", "1"]
    diff = [k for k in range(len(n)) if k >= len(src) or src[k] != n[k]]
    assert set(diff) == {j + 1, len(src), len(src) + 1}, diff                 # only --out's value and the appended pair differ
    assert n[n.index("--wm-aux") + 1] == "lead30" and n[n.index("--w-wm-aux") + 1] == W4S and n[n.index("--wm-rollout-k") + 1:n.index("--wm-rollout-k") + 4] == ["10", "7", "3"]
    assert n[n.index("--seed") + 1] == b and n[n.index("--init-ckpt") + 1].endswith(f"/rh/RH_s{b}/ckpt_last.pt") and n[n.index("--steps") + 1] == "3000"
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"run": r, "source": s, "argv": n}, open(f"{out_dir}/{r}.argv.json", "w"), indent=1)
    return {"source": s, "changed_tokens": {"--out": [src[j + 1], n[j + 1]], "appended": n[len(src):]}, "differing_positions": diff,
            "source_argv_sha256": hashlib.sha256(" ".join(src).encode()).hexdigest(), "argv_sha256": hashlib.sha256(" ".join(n).encode()).hexdigest()}


if A.render_only:
    rec = {"W4": W4S, "runs": {r: render_one(r, A.src_dir, OUT, RUN) for r in RUNS}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rec, open(OUT + "/AXC1_RENDER.json", "w"), indent=1)
    print(json.dumps(rec, indent=1))
    sys.exit(0)

import fcntl, signal, math
for d in (RUN, DONE, RUN + "/logs", RUN + "/argv"):
    os.makedirs(d, exist_ok=True)


def say(m):
    line = time.strftime("%FT%TZ", time.gmtime()) + " " + m
    print(line, flush=True)
    open(RUN + "/logs/chain.log", "a").write(line + "\n")
    open(RUN + "/heartbeat.txt", "w").write(f"{line} pid {os.getpid()}\n")


def post(m):
    """One line in the pod's shared posting file (start and end of each GPU hold)."""
    try:
        open(SHARING, "a").write(f"- {time.strftime('%FT%TZ', time.gmtime())} axc1 (v8proof AXC1 chain): {m}\n")
    except OSError as e:
        say(f"SHARING.md post failed: {e}")


def stop(why):
    say("ZZ AXC1 CHAIN STOP ZZ " + why)
    open(RUN + "/STOP.txt", "w").write(time.strftime("%FT%TZ", time.gmtime()) + " " + why + "\n")
    sys.exit(1)


def step(name, fn):
    if os.path.isfile(f"{DONE}/{name}.done"):
        say(f"skip {name} (done)")
        return
    say(f"step {name} start")
    fn()
    open(f"{DONE}/{name}.done", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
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
tree_shas = lambda: {p: sha_f(TREE + "/" + p) for p in PATCHED}
argv_of = lambda r: json.load(open(f"{RUN}/argv/{r}.argv.json"))["argv"]
asha = lambda r: hashlib.sha256(" ".join(argv_of(r)).encode()).hexdigest()


def run_cpu(name, args, timeout=3 * 3600, env_extra=None):
    e = env_of(True)
    e.update(env_extra or {})
    with open(f"{RUN}/logs/{name}.log", "w") as fh:
        return subprocess.run(args, env=e, cwd=TREE + "/stack/scripts", stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout,
                              preexec_fn=lambda: os.nice(10)).returncode


def check_tree():
    ref = json.load(open(OLD + "/selfcheck/AXRK4_s0/PASS.json"))["tree_shas"]      # the shas AXRK4_s0's selfcheck bound (tree_b2)
    got = tree_shas()
    for p in PATCHED:
        want = C1_SHAS.get(p, ref[p])
        if got[p] != want:
            stop(f"tree_c1 {p} sha256 {got[p][:12]} != {want[:12]}")
    for p in C1_SHAS:
        if got[p] == ref[p]:
            stop(f"tree_c1 {p} equals tree_b2's: the patch is not in the shipped tree")


def render():
    check_tree()
    rec = {"W4": W4S, "tree_shas": tree_shas(), "runs": {r: render_one(r, OLD + "/argv", RUN + "/argv", RUN) for r in RUNS}}
    for r in RUNS:   # the sources must still be the argv AXRK4 ran with (its run record binds argv_sha256)
        s = SRC_OF[r]
        want = json.load(open(f"{OLD}/runs/{s}/RUN_RECORD.json"))["argv_sha256"]
        got = rec["runs"][r]["source_argv_sha256"]
        if want != got:
            stop(f"{s} argv changed since its run")
    json.dump(rec, open(RUN + "/AXC1_RENDER.json", "w"), indent=1)
    say(f"rendered {len(RUNS)} argv, W {W4S}, appended --wm-aux-ctx 1")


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
    if rc != 0 or "SELFCHECK PASS" not in lg:
        stop(f"selfcheck {r} FAILED rc={rc} tail {lg[-300:]!r}")
    sc = json.load(open(out + "/selfcheck.json"))
    if "PASS" not in str(sc["declared_vs_built"]).upper() or not sc["live"].get("pass"):
        stop(f"selfcheck {r}: declared_vs_built / live")
    p, bad = sc.get("wm_aux_probe") or {}, []
    for k in ("predictor_grad_diff_per_level", "head_grad_diff_per_level"):
        if not p.get(k) or not all(x > 0 for x in p[k]):
            bad.append(f"{k} {p.get(k)}")
    for k in ("head_grad_at_w0", "predictor_grad_diff_w0_repeat", "control_repeat_total_diff", "control_repeat_grad_diff", "control_allmasked_term",
              "control_allmasked_total_diff", "control_allmasked_head_grad_diff", "control_allmasked_predictor_grad_diff"):
        if p.get(k) != 0.0:
            bad.append(f"{k}={p.get(k)}")
    if p.get("i2_forward_infer_bit_identical_without_heads") is not True:
        bad.append("i2")
    mw = p.get("measured_weight_in_total")
    if mw is None or abs(mw - W4) > 0.01 * W4:
        bad.append(f"weight {mw} vs {W4S}")
    if p.get("w_wm_aux_declared") != W4:
        bad.append(f"declared {p.get('w_wm_aux_declared')} vs {W4}")
    # card section 4: R2 (new-path predictor gradient, finite and > 0 at every level), R3 c1 / c2 (exactly 0.0 where named), c4 (the contexts the BUILT loss's rollout calls received)
    if not all(math.isfinite(x) and x > 0 for x in p.get("predictor_grad_diff_per_level", [0])):
        bad.append("R2 predictor gradient not finite and > 0")
    cp = p.get("ctx_probe") or {}
    if cp.get("c1_reach111_term_diff") != 0.0:
        bad.append(f"c1 {cp.get('c1_reach111_term_diff')}")
    if cp.get("c2_h0_diff_per_level") != [0.0, 0.0, 0.0] or not (cp.get("c2_later_diff_per_level") or [0])[0] > 0.0:
        bad.append(f"c2 {cp.get('c2_h0_diff_per_level')} / {cp.get('c2_later_diff_per_level')}")
    rb = sc["levers"].get("wm_aux_ctx_readback") or {}
    if rb.get("aux_ctx") != [[1], [1], [1]] or rb.get("loss_ctx") != [[3], [3], [3]] or rb.get("declared") != 1 or sc["levers"].get("wm_aux_ctx") != 1:
        bad.append(f"c4 readback {rb} lever {sc['levers'].get('wm_aux_ctx')}")
    if bad:
        stop(f"selfcheck {r}: {bad}")
    json.dump({"run": r, "PASS": True, "argv_sha256": asha(r), "tree_shas": tree_shas(), "selfcheck_sha256": sha_f(out + "/selfcheck.json"),
               "R2_predictor_grad_diff_per_level_ctx1": p["predictor_grad_diff_per_level"], "ctx_probe": cp, "wm_aux_ctx_readback": rb,
               "measured_weight_in_total": mw, "step0_share_beside": p.get("step0_wmaux_share_of_wm_contribution")}, open(out + "/PASS.json", "w"), indent=1)
    say(f"{r} selfcheck PASS: weight {mw:.4f}, R2 {p['predictor_grad_diff_per_level']}, ctx readback aux {rb['aux_ctx']} loss {rb['loss_ctx']}")


def p1prime():
    """p1' on real data: the tree_c1 selfcheck of AXRK4_s0's argv with the new flag at its default (0) must reproduce AXRK4_s0's selfcheck record (the pod's, same CPU form)."""
    out = f"{RUN}/selfcheck/p1prime_AXRK4_s0"
    os.makedirs(out, exist_ok=True)
    a = list(json.load(open(f"{OLD}/argv/AXRK4_s0.argv.json"))["argv"])
    a[a.index("--out") + 1] = out
    a[a.index("--device") + 1] = "cpu"
    rc = run_cpu("selfcheck_p1prime", TRAIN + a + ["--selfcheck-only"])
    lg = open(f"{RUN}/logs/selfcheck_p1prime.log", errors="replace").read()
    if rc != 0 or "SELFCHECK PASS" not in lg:
        stop(f"p1' selfcheck FAILED rc={rc} tail {lg[-300:]!r}")
    new, old = json.load(open(out + "/selfcheck.json")), json.load(open(f"{OLD}/selfcheck/AXRK4_s0/selfcheck.json"))
    diffs = []

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    diffs.append(f"{path}/{k}: only in {'new' if k in x else 'old'}")
                else:
                    walk(x[k], y[k], f"{path}/{k}")
        elif x != y:
            diffs.append(f"{path}: {str(y)[:80]} -> {str(x)[:80]}")
    walk(new, old, "")
    rec = {"differences": diffs, "keys_new": sorted(new), "keys_old": sorted(old), "levers_equal": new["levers"] == old["levers"],
           "declared_vs_built_equal": new["declared_vs_built"] == old["declared_vs_built"], "live_equal": new["live"] == old["live"],
           "wm_aux_probe_equal": new["wm_aux_probe"] == old["wm_aux_probe"]}
    json.dump(rec, open(RUN + "/P1PRIME.json", "w"), indent=1)
    if not (rec["levers_equal"] and rec["declared_vs_built_equal"] and rec["live_equal"] and rec["wm_aux_probe_equal"]) or sorted(new) != sorted(old):
        stop(f"p1' differs from AXRK4_s0's selfcheck: {diffs[:6]}")
    say(f"p1' PASS: levers, declared-vs-built, live and wm_aux_probe equal to AXRK4_s0's; {len(diffs)} other differences listed in P1PRIME.json")


GPU_S = json.load(open(RUN + "/GPU_USED_S.json")) if os.path.isfile(RUN + "/GPU_USED_S.json") else {"axc1": 0.0}


def compute_apps():
    o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return [x.strip() for x in o.splitlines() if x.strip()]


def gpu_job(name, args, log):
    used = 0.0
    while True:
        while os.path.exists(PRIO):
            say(f"{name}: PRIORITY_refcv9 present, waiting")
            time.sleep(120)
        fd = open(LOCK, "a")
        fcntl.flock(fd, fcntl.LOCK_EX)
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
            post(f"GPU start {name} under the flock; yields to PRIORITY_refcv9 and resumes from ckpt_last.pt")
            with open(log, "a") as fh:
                p = subprocess.Popen(args, env=env_of(False), cwd=TREE + "/stack/scripts", stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                yielded = False
                while p.poll() is None:
                    time.sleep(20)
                    if os.path.exists(PRIO):
                        say(f"{name}: PRIORITY_refcv9 appeared; stopping (resumes from ckpt_last.pt)")
                        p.send_signal(signal.SIGTERM)
                        try:
                            p.wait(120)
                        except subprocess.TimeoutExpired:
                            p.kill(); p.wait()
                        yielded = True
                        open(RUN + "/YIELDS.log", "a").write(f"{time.strftime('%FT%TZ', time.gmtime())} {name} yielded\n")
            used += time.time() - t0
            post(f"GPU end {name} rc {p.returncode}, realised {used:.0f} s{', yielded to PRIORITY_refcv9' if yielded else ''}, flock released")
            if not yielded:
                return p.returncode, used
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            fd.close()


def one_run(r):
    D = f"{RUN}/runs/{r}"
    ps = json.load(open(f"{RUN}/selfcheck/{r}/PASS.json"))
    if ps["argv_sha256"] != asha(r) or ps["tree_shas"] != tree_shas():
        stop(f"run {r}: argv or tree changed since its PASS selfcheck")
    if GPU_S["axc1"] / 3600 >= A.budget_h:
        stop(f"GPU BUDGET {A.budget_h} h reached before {r}")
    os.makedirs(D + "/train", exist_ok=True)
    rc, used = gpu_job(r, TRAIN + argv_of(r), D + "/train.log")
    GPU_S["axc1"] += used
    json.dump(GPU_S, open(RUN + "/GPU_USED_S.json", "w"))
    ck = D + "/train/ckpt_last.pt"
    lg = open(D + "/train.log", errors="replace").read()
    if rc != 0 or not os.path.isfile(ck) or "DONE {" not in lg:
        stop(f"run {r} FAILED rc={rc}; tail {lg[-300:]!r}")
    json.dump({"run": r, "ckpt": ck, "ckpt_sha256": sha_f(ck), "argv_sha256": ps["argv_sha256"], "gpu_s": round(used), "gpu": "RTX A5000 (pod)"}, open(D + "/RUN_RECORD.json", "w"), indent=1)
    say(f"run {r} done: ckpt sha256 {sha_f(ck)[:16]}, {used / 60:.0f} GPU-min")
    if GPU_S["axc1"] > A.budget_h * 3600:
        stop(f"GPU BUDGET {A.budget_h} h exceeded after {r}: realised {GPU_S['axc1']:.0f} s")
    if r == RUNS[0]:                                   # card section 6 stop (2): the pace of s0 decides whether s1 starts
        sm = json.load(open(D + "/train/summary.json"))
        pace = float(sm["seconds"]) / float(sm["steps"])
        say(f"{r} pace {pace:.3f} s/step (stop above {STEP_S_MAX}), gpu_s {used:.0f} (stop above {GPU_S_MAX_S0:.0f})")
        if pace > STEP_S_MAX or used > GPU_S_MAX_S0:
            stop(f"card section 6 stop (2): {r} pace {pace:.3f} s/step or gpu_s {used:.0f} above the limits ({STEP_S_MAX} / {GPU_S_MAX_S0:.0f}); {RUNS[1]} NOT started; report")


def export(r):
    if sha_f(CDB_PIN + "/tanitad/models/v8f_mini.py") != CDB_V8F_SHA:
        stop("export: pinned tree_cdb v8f_mini.py sha256 mismatch")
    D = f"{RUN}/runs/{r}"
    os.makedirs(D + "/stripped", exist_ok=True)
    rc = run_cpu(f"export_{r}", [PY, "-P", TREE + "/stack/scripts/v8f_wm_aux_export.py", "export", D + "/train/ckpt_last.pt", D + "/stripped/ckpt_stripped.pt", "--pinned-stack", CDB_PIN], timeout=3600)
    if rc != 0:
        stop(f"export (i1) {r} failed rc={rc}")


def main():
    say(f"AXC1 pod chain start pid {os.getpid()} W {W4S} mode {'selfcheck-only' if A.selfcheck_only else 'full'}")
    step("render", render)
    todo = [r for r in RUNS if not os.path.isfile(f"{DONE}/selfcheck_{r}.done")]
    if todo:
        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(max_workers=max(1, A.sc_workers)) as ex:
            rcs = dict(zip(todo, ex.map(sc_run, todo)))
        for r in todo:
            step(f"selfcheck_{r}", lambda r=r: selfcheck(r, rcs[r]))
    if A.selfcheck_only:
        if not A.no_p1:
            step("p1prime", p1prime)
        open(RUN + "/AXC1_SELFCHECK_ONLY.DONE", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
        say("ZZ AXC1 SELFCHECK-ONLY DONE ZZ")
        return
    for r in RUNS:
        step(f"run_{r}", lambda r=r: one_run(r))
    for r in RUNS:
        step(f"export_{r}", lambda r=r: export(r))
    open(RUN + "/AXC1_CHAIN.DONE", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
    say("ZZ AXC1 CHAIN DONE ZZ")


try:
    main()
except SystemExit:
    raise
except Exception:
    stop("EXCEPTION " + traceback.format_exc()[-600:])
