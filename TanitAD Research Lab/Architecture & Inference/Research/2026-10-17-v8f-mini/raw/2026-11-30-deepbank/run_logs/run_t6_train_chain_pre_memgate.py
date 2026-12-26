"""run_t6_train_chain.py -- DEEPBANK after the prelaunch (run_t6_prelaunch.py): waits for C:/Users/Admin/deepbank/prelaunch.rc, requires
prelaunch/PRELAUNCH.json pass == True, then mints T6_s0 and T6_s1 (kit2/db_chk.py mint, which runs prep; the token is never hand-written) and trains
T6_s0 then T6_s1 (kit2/db_arm_run.py: control b4, the token, the checker's `run`, under the shared GPU lock it takes itself). Each step writes
C:/Users/Admin/deepbank/done_t6/<step>.done; a relaunch skips finished steps. Stops at the first failure. Ends with t6_chain.rc."""
import json, os, subprocess, sys, time

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
KIT3 = "F:/TanitAD-scratch/rollhist/deepbank/kit3"  # fastlock_run.py: the lock helper polls every 2 s (run 2, 2026-12-02)
R = "C:/Users/Admin/deepbank"
L3 = "C:/Users/Admin/lever3"
DONE = R + "/done_t6"
os.makedirs(DONE, exist_ok=True)


def say(s):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}", flush=True)


def step(name, argv, log_path, check=None):
    if os.path.isfile(f"{DONE}/{name}.done"):
        say(f"step {name}: done already, skipped")
        return
    say(f"step {name}: {' '.join(argv)}")
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with open(log_path, "a", encoding="utf-8") as fh:
        rc = subprocess.run([PY, "-u"] + argv, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    bad = check() if check else None
    if rc != 0 or bad:
        say(f"ZZ T6 CHAIN FAIL ZZ {name} rc={rc} {bad or ''} (log {log_path})")
        sys.exit(1)
    open(f"{DONE}/{name}.done", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    say(f"step {name}: rc 0")


say("waiting for prelaunch.rc")
while not os.path.isfile(R + "/prelaunch.rc"):
    time.sleep(60)
pre = json.load(open(R + "/prelaunch/PRELAUNCH.json")) if os.path.isfile(R + "/prelaunch/PRELAUNCH.json") else {}
if pre.get("pass") is not True:
    say(f"ZZ T6 CHAIN FAIL ZZ prelaunch not PASS: {pre.get('stopped')}")
    sys.exit(1)
say("prelaunch PASS")
for s in (0, 1):
    arm = f"T6_s{s}"
    tok = f"{L3}/runs/{arm}/gate/gate_gatetok.json"
    step(f"mint_{arm}", [KIT2 + "/db_chk.py", "mint", arm], f"{L3}/runs/{arm}/gate_mint.log",
         check=lambda tok=tok: None if os.path.isfile(tok) else f"no token at {tok}")
for s in (0, 1):
    arm = f"T6_s{s}"
    step(f"train_{arm}", [KIT3 + "/fastlock_run.py", KIT2 + "/db_arm_run.py", arm], f"{L3}/runs/{arm}/train_chain.log",
         check=lambda arm=arm: None if os.path.isfile(f"{L3}/runs/{arm}/ARM_DONE") else f"no ARM_DONE for {arm}")
say("ZZ T6 CHAIN DONE ZZ")
