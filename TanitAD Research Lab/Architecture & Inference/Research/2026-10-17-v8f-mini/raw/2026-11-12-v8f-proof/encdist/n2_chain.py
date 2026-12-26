"""n2_chain.py -- note ADD175_N2 on box 2, a RESUMABLE chain (done files in D:/tanitad/encdist/done_n2/). Order: i0-4x10 + i1-4x10 (E0: i1 first, then the E0 4 x 10 re-encode with i0 against the
cache's pool4x10, max abs 0.0, same device), the four other re-encodes, the five reads, the assemble. Realised GPU time is checked before each re-encode: stop at 1.5 h.
Writes D:/tanitad/encdist/N2_DONE.txt or N2_STOP.txt. Stays inside D:/tanitad/."""
import json, os, subprocess, sys, time
sys.dont_write_bytecode = True
R = "D:/tanitad/encdist"
CODE, RUN, DONE, LOGS, REFS = f"{R}/code", f"{R}/run", f"{R}/done_n2", f"{R}/logs", f"{R}/readin"
CACHE = "D:/tanitad/cache_full/train"
BUDGET_S = 1.5 * 3600
ARMS = ("E0", "E1_s0", "E1_s1", "E1_s2", "EP_s0")
ENV = {"PYTHONPATH": ";".join([CODE, f"{CODE}/src"]), "PYTHONIOENCODING": "utf-8"}
GP = f"{RUN}/gpu_budget_n2.json"


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def stop(msg):
    open(f"{R}/N2_STOP.txt", "a").write(f"{stamp()} {msg}\n"); print(f"ZZN2-STOP {msg}", flush=True); sys.exit(9)


def used():
    return json.load(open(GP))["seconds"] if os.path.exists(GP) else 0.0


def step(name, argv, expect=(), gpu=False):
    if os.path.exists(f"{DONE}/{name}.done"):
        print(f"{stamp()} skip {name}", flush=True); return
    if gpu and used() > BUDGET_S:
        stop(f"realised GPU time {used() / 3600:.2f} h exceeds the 1.5 h stop before {name}")
    os.makedirs(LOGS, exist_ok=True); os.makedirs(DONE, exist_ok=True)
    t0 = time.time()
    with open(f"{LOGS}/n2_{name}.log", "ab") as lg:
        rc = subprocess.call([sys.executable, "-I"] + argv, stdout=lg, stderr=subprocess.STDOUT, env={**os.environ, **ENV}, cwd=CODE)
    if gpu:
        d = json.load(open(GP)) if os.path.exists(GP) else {"seconds": 0.0, "steps": {}}
        d["seconds"] += time.time() - t0; d["steps"][name] = time.time() - t0; json.dump(d, open(GP, "w"), indent=1)
    miss = [p for p in expect if not os.path.exists(p)]
    if rc != 0 or miss:
        stop(f"{name} rc={rc} missing={miss} (log {LOGS}/n2_{name}.log)")
    open(f"{DONE}/{name}.done", "w").write(f"{stamp()} rc 0 {time.time() - t0:.0f}s\n"); print(f"{stamp()} {name} done {time.time() - t0:.0f}s", flush=True)


def main():
    if os.path.exists(f"{R}/N2_STOP.txt"):
        print("N2_STOP.txt present: fix, delete it, relaunch"); sys.exit(9)
    sel, fr = f"{R}/work/S2_SEL.npz", f"{R}/frames/read"
    for arm in ARMS:
        t = f"{RUN}/tokens/{arm}"
        a = [f"{CODE}/encdist_reencode4.py", "--arm", arm, "--sel", sel, "--frames-dir", fr, "--out", t, "--cache-root", CACHE, "--same-device", "--device", "cuda"]
        if arm == "E0":
            a += ["--i1"]
        else:
            a += ["--lora", f"{RUN}/{arm}/lora_head_{arm}.pt"]
        step(f"reencode4_{arm}", a, expect=[f"{t}/reencode4.json", f"{t}/DEP4_MID.f16", f"{t}/DEP4_FAR.f16"], gpu=True)
        if arm == "E0":
            i1 = json.load(open(f"{t}/i1_4x10.json")); i0 = json.load(open(f"{t}/reencode4.json"))["i0"]
            if not (i1["PASS"] and i0["PASS"]):
                stop(f"route FAIL: i1-4x10 {i1['PASS']} i0-4x10 {i0['PASS']}; nothing is read (-ROUTE)")
    common = ["--run", RUN, "--work", f"{RUN}/rwork", "--refs", f"{REFS}/refs", "--code", f"{CODE}/add173", f"{REFS}/pyt"]
    for arm in ARMS:
        step(f"read4_{arm}", [f"{CODE}/n2_read.py", "read", "--arm", arm] + common, expect=[f"{RUN}/preds4/{arm}_f1.npz"])
    step("assemble4", [f"{CODE}/n2_read.py", "assemble"] + common + ["--s2-result", f"{REFS}/ctl/RESULT_ADD173_S2.json", "--sel-json", f"{REFS}/ctl/S2_SEL.json", "--kf-diag", f"{REFS}/ctl/KF_DIAG.json"],
         expect=[f"{RUN}/RESULT_ADD175_N2.json"])
    open(f"{R}/N2_DONE.txt", "w").write(f"ZZN2-DONE {stamp()} gpu_s {used():.0f}\n"); print("ZZN2-DONE", flush=True)


if __name__ == "__main__":
    main()
