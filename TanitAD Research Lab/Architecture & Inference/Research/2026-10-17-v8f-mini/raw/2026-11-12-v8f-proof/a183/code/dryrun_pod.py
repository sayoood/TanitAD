#!/usr/bin/env python3
"""dryrun_pod.py -- ADD183 pod CPU dry run on REAL data (no GPU: CUDA_VISIBLE_DEVICES empty, nice 19, 1 thread; everything under /workspace/v8proof/a183/dryrun, nothing else touched).
  A  selfcheck of INTW_s0_p1 (the trainer's own gate incl. the train-only reach probe r1 on a real batch)               -> judged by a183_chain.judge_selfcheck
  B  a 2-step CPU phase-1 run from the same argv                                                                         -> the checkpoint judged by a183_chain.compare_state (only the adapter moved vs RH_s0)
  C  selfcheck of INTW_s0_p2 with --init-ckpt = B's checkpoint (r3 + the K-B2 lineage clause on the real bank)           -> judged by judge_selfcheck
Writes dryrun/RESULT.json and a progress file. Run detached: setsid nohup <venv python> -P dryrun_pod.py < /dev/null > dryrun.out 2>&1 &"""
import json, os, subprocess, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a183_chain as C

R, Q = "/workspace/v8proof", "/workspace/v8proof/a183"
D = Q + "/dryrun"
T = Q + "/tree_a183/stack/scripts/v8f_mini_train.py"
PY = R + "/venv/bin/python"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
           PYTHONPATH=":".join([Q + "/tree_a183/stack", Q + "/tree_a183/stack/scripts", Q + "/tree_a183"]))
os.makedirs(D, exist_ok=True)


def prog(m):
    line = time.strftime("%FT%TZ", time.gmtime()) + " " + m
    print(line, flush=True)
    open(D + "/progress.txt", "a").write(line + "\n")


def argv_of(u, out, init=None, steps=None):
    a = list(json.load(open(f"{Q}/dry/{u}.argv.json"))["argv"])
    a[a.index("--out") + 1] = out
    a[a.index("--device") + 1] = "cpu"
    if init:
        a[a.index("--init-ckpt") + 1] = init
    if steps:
        a[a.index("--steps") + 1] = str(steps)
    return a


def run(name, a, extra=()):
    t0 = time.time()
    with open(f"{D}/{name}.log", "w") as fh:
        rc = subprocess.run(["nice", "-n", "19", PY, "-P", T] + a + list(extra), env=ENV, cwd=os.path.dirname(T), stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=4 * 3600).returncode
    prog(f"{name} rc {rc} in {time.time() - t0:.0f} s")
    return rc, open(f"{D}/{name}.log", errors="replace").read()


res = {}
# A
outA = D + "/A"
aA = argv_of("INTW_s0_p1", outA)
rc, lg = run("A", aA, ["--selfcheck-only"])
scA = json.load(open(outA + "/selfcheck.json")) if os.path.isfile(outA + "/selfcheck.json") else {}
res["A_p1_selfcheck_bad"] = C.judge_selfcheck("INTW_s0_p1", scA, lg, rc, aA, C.BASE_SHA["0"])
res["A_train_only_probe"] = scA.get("train_only_probe")
res["A_levers_train_only"] = {k: v for k, v in (scA.get("levers", {}).get("train_only") or {}).items() if k != "trainable"}
json.dump(res, open(D + "/RESULT.json", "w"), indent=1)
if res["A_p1_selfcheck_bad"]:
    prog("A FAILED the judge: " + str(res["A_p1_selfcheck_bad"])[:600])
    prog("ZZ DRYRUN STOP ZZ")
    sys.exit(1)
# B
outB = D + "/B"
aB = argv_of("INTW_s0_p1", outB, steps=2)
rc, lg = run("B", aB, ["--ckpt-every", "1000"])
ckB = outB + "/ckpt_last.pt"
if rc != 0 or not os.path.isfile(ckB):
    prog(f"B FAILED rc {rc}: {lg[-500:]!r}")
    res["B"] = "FAILED"
    json.dump(res, open(D + "/RESULT.json", "w"), indent=1)
    sys.exit(1)
res["B_p1_ckpt_vs_RH_s0_bad"] = C.check_p1_artifact("INTW_s0", ckB)
json.dump(res, open(D + "/RESULT.json", "w"), indent=1)
# C: the phase-2 argv with the real init = B's checkpoint
outC = D + "/C"
aC = argv_of("INTW_s0_p2", outC, init=ckB)
rc, lg = run("C", aC, ["--selfcheck-only"])
scC = json.load(open(outC + "/selfcheck.json")) if os.path.isfile(outC + "/selfcheck.json") else {}
res["C_p2_selfcheck_bad"] = C.judge_selfcheck("INTW_s0_p2", scC, lg, rc, aC, C.sha_f(ckB))
res["C_kb2"] = (scC.get("info", {}).get("dagger") or {}).get("kb2")
res["C_init_ckpt"] = scC.get("info", {}).get("init_ckpt")
json.dump(res, open(D + "/RESULT.json", "w"), indent=1)
prog("ZZ DRYRUN DONE " + json.dumps({k: (v if isinstance(v, (list, str)) and len(str(v)) < 200 else "...") for k, v in res.items() if k.endswith("_bad")}))
