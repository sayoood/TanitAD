"""run_t6_prelaunch.py -- DEEPBANK, after both banks and k-bank-repro PASS (card section 4): for T6_s0 and T6_s1,
(1) the GPU selfcheck (lever 3's l3_gpu_smoke.py on the launch argv, --sc-dir runs/T6_sK/selfcheck, which the gate reads; it takes and releases the
    shared dev-box GPU lock itself), then
(2) k-reach in its three modes (count, only3, drop3) under the shared GPU lock, taken here once for the six runs and released in a finally block.
Writes C:/Users/Admin/deepbank/prelaunch/PRELAUNCH.json. Stops at the first failure. Never forces another holder's lock.
usage: run_t6_prelaunch.py [--seeds 0,1] [--lock-wait-s 7200]"""
import argparse, json, os, subprocess, sys, time

sys.dont_write_bytecode = True
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
KIT3 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
ROOT = "C:/Users/Admin/lever3"
OUT = "C:/Users/Admin/deepbank/prelaunch"
sys.path.insert(0, L3KIT)
import l3_gpulock as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="0,1")
ap.add_argument("--lock-wait-s", type=int, default=7200)
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
res = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "smoke": {}, "kreach": {}, "pass": False}


def log(s):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}", flush=True)


def save():
    json.dump(res, open(f"{OUT}/PRELAUNCH.json", "w"), indent=1)


env = dict(os.environ)
env.pop("CUDA_VISIBLE_DEVICES", None)
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONDONTWRITEBYTECODE"] = "1"
seeds = [int(s) for s in a.seeds.split(",")]
try:
    for s in seeds:
        arm = f"T6_s{s}"
        log(f"smoke {arm}: start")
        r = subprocess.run([PY, L3KIT + "/l3_gpu_smoke.py", arm, "--root", ROOT, "--wait", str(a.lock_wait_s),
                            "--sc-dir", f"{ROOT}/runs/{arm}/selfcheck"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        open(f"{OUT}/smoke_{arm}.log", "w", encoding="utf-8").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
        gs = json.load(open(f"{ROOT}/runs/{arm}/gpu_smoke/GPU_SMOKE.json")) if os.path.isfile(f"{ROOT}/runs/{arm}/gpu_smoke/GPU_SMOKE.json") else {}
        res["smoke"][arm] = {"rc": r.returncode, "status": gs.get("status"), "wall_s": gs.get("wall_s"), "peak_alloc_mib": gs.get("peak_alloc_mib"),
                             "peak_reserved_mib": gs.get("peak_reserved_mib"), "selfcheck_result": gs.get("selfcheck_result"), "lock_released": gs.get("lock_released")}
        log(f"smoke {arm}: rc {r.returncode} status {gs.get('status')}")
        save()
        if gs.get("status") != "PASS":
            raise SystemExit(f"smoke {arm} not PASS")
    job = "db-kreach-T6"
    log(f"k-reach: taking the GPU lock (wait up to {a.lock_wait_s} s)")
    if not L.take(job, a.lock_wait_s):
        res["kreach"]["blocked"] = L.holder()
        raise SystemExit(f"GPU lock not granted: {L.holder()}")
    try:
        for s in seeds:
            arm = f"T6_s{s}"
            for mode in ("count", "only3", "drop3"):
                d = f"{OUT}/kreach/{arm}/{mode}"
                os.makedirs(d, exist_ok=True)
                rj = f"{OUT}/kreach/{arm}/KREACH_{mode}.json"
                log(f"k-reach {arm} {mode}: start")
                t = time.time()
                r = subprocess.run([PY, KIT3 + "/db_kreach.py", f"{ROOT}/runs/{arm}/argv.json", d, rj, "--mode", mode], env=env,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
                open(f"{OUT}/kreach/{arm}/kreach_{mode}.log", "w", encoding="utf-8").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
                rec = json.load(open(rj)) if os.path.isfile(rj) else {}
                res["kreach"][f"{arm}:{mode}"] = {"rc": r.returncode, "wall_s": round(time.time() - t, 1),
                                                  **{k: rec.get(k) for k in ("mode_pass", "verdict", "counts_by_tick", "selfcheck_ok", "dagger_probe_pass", "refused", "message", "n_apply_with_draw")}}
                log(f"k-reach {arm} {mode}: rc {r.returncode} mode_pass {rec.get('mode_pass')} counts {rec.get('counts_by_tick')}")
                save()
                if rec.get("mode_pass") is not True:
                    raise SystemExit(f"k-reach {arm} {mode} not PASS")
    finally:
        res["kreach"]["lock_released"] = L.release(job)
    res["pass"] = True
except SystemExit as e:
    res["stopped"] = str(e)
finally:
    res["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print("ZZ T6 PRELAUNCH", "PASS" if res["pass"] else "FAIL " + str(res.get("stopped")), flush=True)
sys.exit(0 if res["pass"] else 1)
