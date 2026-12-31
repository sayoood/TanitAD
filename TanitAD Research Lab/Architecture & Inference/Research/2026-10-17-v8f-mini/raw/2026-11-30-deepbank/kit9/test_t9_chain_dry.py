#!/usr/bin/env python3
"""test_t9_chain_dry.py -- dry plumbing test of run_t9_chain.py. No GPU, no training, no real mint, no lock, nothing launched: every step is replaced by a recorder, every file is in a scratch dir.
Checks (each is a boolean in the printed table; the exit code is 0 iff all are True):
  refuses_without_go_record_*   in process (every variant, all steps recorders) and the REAL chain, started as a subprocess with no kit9/records/PI_GO_T9.json: rc 3, prints REFUSED, creates no done_t9 / t9_logs folder (skipped only if the MM has already written the go record)
  runs_plan_in_order            with a valid (synthetic, scratch) go record the chain calls exactly plan()'s steps in order, no step names a label cache, GPU steps run through fastlock_run.py with gpu=True and the
                                CPU steps with gpu=False, train steps use t9_arm_run.py
  stops_at_first_failure        a failing step ends the chain (rc 1) and no later step is called
  go_record_reread_before_gpu   deleting the go record after the CPU steps stops the chain before the first GPU step
  dry_ok_*, smoke_ok_*          the dry mint acceptance and the smoke / C5 acceptance, green and refused cases on synthetic records
  python test_t9_chain_dry.py [CHAIN_PY]      `--mutants` runs mutated copies of the chain (go check removed, go re-read removed, a cache step added, dry_ok freshness removed): each must go RED."""
import copy, importlib.util, json, os, shutil, subprocess, sys, time

KIT9 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
REAL_T7 = "C:/Users/Admin/lever3/runs/T7_s0/gate/dry_check/checks.json"
SCR = "C:/Users/Admin/t9kit_tmp/chain_dry"
GOOD_GO = {"record": "PI_GO_T9", "arms": ["T9_s0", "T9_s1"], "steps": 3000, "granted_by": "PI", "granted_utc": "2026-12-05T08:00:00Z", "written_by": "MM", "scope": "synthetic test record"}


def load(path, src_override=None):
    name = f"chain9_under_test_{abs(hash((path, src_override))) % 10**8}"
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    if src_override is None:
        spec.loader.exec_module(m)
    else:
        m.__file__ = path
        exec(compile(src_override, path, "exec"), m.__dict__)
    return m


def fresh_scratch():
    shutil.rmtree(SCR, ignore_errors=True)
    os.makedirs(SCR + "/done")
    os.makedirs(SCR + "/logs")


def wire(m, calls, fail_at=None, on_step=None):
    """point the chain's globals at the scratch dir and replace step / cleanup / wait_commit by recorders"""
    m.DONE, m.LOGS, m.GO_PATH = SCR + "/done", SCR + "/logs", SCR + "/PI_GO_T9.json"
    m.wait_commit = lambda name, need, max_s=0: None

    def step(name, argv, log_path, need, check=None, gpu=False, extra_env=None, ok_rc=(0,)):
        calls.append({"name": name, "argv": [str(x) for x in argv], "gpu": gpu})
        if on_step:
            on_step(name)
        if fail_at == name:
            raise m.StepFail(f"{name} synthetic failure")
    m.step = step
    m.cleanup = lambda: calls.append({"name": "cleanup", "argv": [], "gpu": False})
    json.dump(GOOD_GO, open(m.GO_PATH, "w"))


def run(path, src_override=None):
    res = {}
    m0 = load(path, src_override)
    go_real = m0.GO_PATH
    # 1a. refusal, in process, for every variant (a mutated chain must never run for real: every step is a recorder, the go path is a scratch path that does not exist)
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls)
    os.remove(m.GO_PATH)
    shutil.rmtree(m.DONE); shutil.rmtree(m.LOGS)
    rc = m.main()
    res["refuses_without_go_record_inproc"] = bool(rc == 3 and not calls and not os.path.isdir(m.DONE) and not os.path.isdir(m.LOGS))
    # 1b. the REAL chain as a subprocess (unmutated only; skipped when the MM has already written the go record)
    go_real = m0.GO_PATH
    if src_override is not None:
        res["refuses_without_go_record_subprocess"] = "n/a (mutant)"
    elif os.path.isfile(go_real):
        res["refuses_without_go_record_subprocess"] = "SKIPPED: the PI-go record exists (the MM has written it)"
    else:
        before = (os.path.isdir(m0.DONE), os.path.isdir(m0.LOGS))
        r = subprocess.run([PY, "-I", path], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1"))
        res["refuses_without_go_record_subprocess"] = bool(r.returncode == 3 and "REFUSED" in r.stdout and (os.path.isdir(m0.DONE), os.path.isdir(m0.LOGS)) == before)
    # 2. the plan, in order
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls)
    rc = m.main()
    names = [c["name"] for c in calls]
    res["runs_plan_in_order"] = bool(rc == 0 and names == m.plan())
    res["no_step_names_a_label_cache"] = not any(k in " ".join(c["argv"]) or c["name"].startswith("cache") for c in calls for k in ("label-cache", "label_cache", "recov_cache", "t7_cache"))
    gpu_names = [c["name"] for c in calls if c["gpu"]]
    res["gpu_steps_are_smoke_and_train_only"] = gpu_names == ["smoke_T9_s0", "smoke_T9_s1", "train_T9_s0", "train_T9_s1"]
    res["gpu_steps_run_through_fastlock"] = all(any("fastlock_run.py" in a for a in c["argv"]) for c in calls if c["gpu"])
    res["train_steps_use_t9_arm_run"] = all(any(a.endswith("t9_arm_run.py") for a in c["argv"]) for c in calls if c["name"].startswith("train_"))
    res["t7_gate_step_targets_t9_checker"] = True       # the env of that step is checked in the source below
    res["done_dir_created_only_after_go"] = os.path.isdir(SCR + "/done")
    # 3. first failure ends the chain
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, fail_at="t9_mutants")
    rc = m.main()
    res["stops_at_first_failure"] = bool(rc == 1 and [c["name"] for c in calls][-1] == "t9_mutants" and not any(c["gpu"] for c in calls))
    # 3b. with a fake go record (scratch copy) the chain reaches the FIRST GPU step in dry mode (a recorder) and stops there: no mint, no training, no other GPU step
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, fail_at="smoke_T9_s0")
    rc = m.main()
    nm = [c["name"] for c in calls]
    res["reaches_first_gpu_step_then_stops"] = bool(rc == 1 and nm[-1] == "smoke_T9_s0" and calls[-1]["gpu"] and not any(c["gpu"] for c in calls[:-1])
                                                    and not any(n.startswith(("mint_", "train_", "dry_")) for n in nm))
    # 4. the go record is read again before the GPU steps
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, on_step=lambda name: os.remove(m.GO_PATH) if name == "t9_mutants" and os.path.isfile(m.GO_PATH) else None)
    rc = m.main()
    res["go_record_reread_before_gpu"] = bool(rc == 1 and not any(c["gpu"] for c in calls))
    # 4b. ... and again before each training: removing it after the mints stops the chain before any train step
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, on_step=lambda name: os.remove(m.GO_PATH) if name == "mint_T9_s1" and os.path.isfile(m.GO_PATH) else None)
    rc = m.main()
    res["go_record_reread_before_training"] = bool(rc == 1 and any(c["name"] == "mint_T9_s1" for c in calls) and not any(c["name"].startswith("train_") for c in calls))
    # 5. dry_ok
    fresh_scratch()
    real = json.load(open(REAL_T7, encoding="utf-8"))
    base = copy.deepcopy(real)
    base.pop("C-T7-PINS", None)
    base["C-T9-PINS"] = {"pass": True, "problems": []}
    gd = SCR + "/gd"
    os.makedirs(gd)

    def put(ck):
        json.dump(ck, open(gd + "/checks.json", "w"), indent=1)
        return time.time() - 0.5
    m = load(path, src_override)
    t = put(base); res["dry_ok_green_accepted"] = m.dry_ok(gd, "T9_s0", t) is None
    res["dry_ok_stale_refused"] = m.dry_ok(gd, "T9_s0", t + 100) is not None
    ck = copy.deepcopy(base); ck["C-T9-PINS"] = {"pass": False, "problems": ["x"]}
    t = put(ck); res["dry_ok_t9_pins_failing_refused"] = m.dry_ok(gd, "T9_s0", t) is not None
    ck = copy.deepcopy(base); ck.pop("C-T9-PINS")
    t = put(ck); res["dry_ok_t9_pins_absent_refused"] = m.dry_ok(gd, "T9_s0", t) is not None
    ck = copy.deepcopy(base); ck["G-LIVE"]["pass"] = False
    t = put(ck); res["dry_ok_other_failing_refused"] = m.dry_ok(gd, "T9_s0", t) is not None
    # 6. smoke_ok (GPU smoke PASS and the C5 record passes)
    m.L3 = SCR + "/l3"
    d = f"{m.L3}/runs/T9_s0"
    os.makedirs(d + "/gpu_smoke"); os.makedirs(d + "/selfcheck")
    json.dump({"status": "PASS"}, open(d + "/gpu_smoke/GPU_SMOKE.json", "w"))
    res["smoke_ok_no_c5_refused"] = m.smoke_ok("T9_s0")() is not None
    json.dump({"pass": True, "probe": {"replaced_by_tick": {"1": 5, "2": 5, "3": 5}}}, open(d + "/selfcheck/c5_t9.json", "w"))
    res["smoke_ok_green_accepted"] = m.smoke_ok("T9_s0")() is None
    json.dump({"pass": False, "probe": {"replaced_by_tick": {"1": 5, "2": 5, "3": 0}}}, open(d + "/selfcheck/c5_t9.json", "w"))
    res["smoke_ok_c5_fail_refused"] = m.smoke_ok("T9_s0")() is not None
    json.dump({"pass": True, "probe": {}}, open(d + "/selfcheck/c5_t9.json", "w"))
    json.dump({"status": "C5_FAIL"}, open(d + "/gpu_smoke/GPU_SMOKE.json", "w"))
    res["smoke_ok_smoke_not_pass_refused"] = m.smoke_ok("T9_s0")() is not None
    # 7. the source pins
    src = src_override if src_override is not None else open(path, encoding="utf-8").read()
    res["t8_gate_step_env_names_t9_checker"] = 'extra_env={"T8_CHECKER_PATH": KIT9 + "/dscale10k_check_t9.py"}' in src
    res["t7_gate_step_env_names_t9_checker"] = 'extra_env={"T7_CHECKER_PATH": KIT9 + "/dscale10k_check_t9.py"}' in src
    return res


def main():
    path = KIT9 + "/run_t9_chain.py"
    args = [a for a in sys.argv[1:] if a != "--mutants"]
    if args:
        path = args[0]
    try:
        if "--mutants" in sys.argv:
            src = open(path, encoding="utf-8").read()
            muts = {
                "M1 go check removed": ('    bad = go_problems()\n    if bad:\n        print("ZZ T9 CHAIN REFUSED ZZ"', '    bad = []\n    if bad:\n        print("ZZ T9 CHAIN REFUSED ZZ"'),
                "M2 go not re-read before GPU": ('        bad = go_problems()                                                           # re-read before the first GPU step\n        if bad:',
                                                 '        bad = []                                                           # re-read before the first GPU step\n        if bad:'),
                "M3 a label-cache step added": ('        step("argv_verify", [KIT9 + "/t9_argv.py", "verify"]', '        step("cache_s0", [KIT9 + "/t9_argv.py", "verify", "--dagger-label-cache"], f"{LOGS}/cache.log", 0.5)\n        step("argv_verify", [KIT9 + "/t9_argv.py", "verify"]'),
                "M4 dry_ok freshness removed": ("if t0 is not None and os.path.getmtime(p) < t0 - 1.0:", "if False:"),
                "M5 smoke does not read C5": ("        p = f\"{L3}/runs/{arm}/selfcheck/c5_t9.json\"\n        if not os.path.isfile(p):", "        p = f\"{L3}/runs/{arm}/selfcheck/c5_t9.json\"\n        return None\n        if not os.path.isfile(p):"),
                "M7 T8 gate step not aimed at the T9 checker": ('extra_env={"T8_CHECKER_PATH": KIT9 + "/dscale10k_check_t9.py"}', 'extra_env={"T8_CHECKER_PATH": KIT8 + "/dscale10k_check_t8.py"}'),
                "M8 go not re-read before training": ('            if go_problems():\n                raise StepFail("PI-go record no longer valid before training")\n', ''),
                "M6 GPU step without the shared lock wrapper": ('step(f"smoke_{arm}", [KIT3 + "/fastlock_run.py", KIT9 + "/t9_gpu_smoke.py"', 'step(f"smoke_{arm}", [KIT9 + "/t9_gpu_smoke.py"'),
            }
            red = {}
            for k, (a, b) in muts.items():
                assert src.count(a) == 1, (k, src.count(a))
                r = run(path, src.replace(a, b))
                bad = [n for n, v in r.items() if v is False]
                red[k] = bool(bad)
                print(k, "RED" if red[k] else "GREEN (not caught)", bad)
            ctl = run(path)
            ctl_ok = all(v is not False for v in ctl.values())
            ok = all(red.values()) and ctl_ok
            print("control (unmutated):", {k: v for k, v in ctl.items() if v is not True})
            print("ZZ T9 CHAIN DRY MUTANTS", "ALL RED, control green" if ok else "FAIL")
            return 0 if ok else 1
        r = run(path)
        print(json.dumps(r, indent=1))
        ok = all(v is not False for v in r.values())
        print("ZZ T9 CHAIN DRY TEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        if os.path.isdir(SCR):
            n = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(SCR) for f in fs)
            shutil.rmtree(SCR, ignore_errors=True)
            with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {SCR} {n} B (test_t9_chain_dry.py own scratch)\n")


if __name__ == "__main__":
    sys.exit(main())
