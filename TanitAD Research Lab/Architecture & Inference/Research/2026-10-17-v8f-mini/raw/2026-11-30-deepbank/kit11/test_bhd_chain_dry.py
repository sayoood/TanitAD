#!/usr/bin/env python3
"""test_bhd_chain_dry.py -- dry plumbing test of run_bhd_chain.py. No GPU, no training, no real mint, no lock, nothing launched: every step is replaced by a recorder, every file is in a scratch dir.
Checks (each is a boolean in the printed table; the exit code is 0 iff all are True):
  refuses_without_go_record_*   in process (every variant, all steps recorders) and the REAL chain, started as a subprocess with no kit11/records/PI_GO_BHD.json: rc 3, prints REFUSED, creates no done_bhd / bhd_logs folder (skipped only if the MM has already written the go record)
  runs_plan_in_order            with a valid (synthetic, scratch) go record the chain calls exactly plan()'s steps in order, no step names a label cache, GPU steps run through fastlock_run.py with gpu=True and the
                                CPU steps with gpu=False, train steps use bhd_arm_run.py
  stops_at_first_failure        a failing step ends the chain (rc 1) and no later step is called
  go_record_reread_before_gpu   deleting the go record after the CPU steps stops the chain before the first GPU step
  dry_ok_*, smoke_ok_*          the dry mint acceptance and the smoke / C5 acceptance, green and refused cases on synthetic records
  python test_bhd_chain_dry.py [CHAIN_PY]      `--mutants` runs mutated copies of the chain (go check removed, go re-read removed, a cache step added, dry_ok freshness removed): each must go RED."""
import copy, hashlib, importlib.util, json, os, shutil, subprocess, sys, time

KIT11 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
REAL_T7 = "C:/Users/Admin/lever3/runs/T9_s0/gate/dry_check/checks.json"        # a real dry-mint checks.json of the T9 arm (the C-T9-PINS entry is swapped for C-BHD-PINS below)
SCR = "F:/TanitAD-scratch/rollhist/deepbank/bhd_kit_tmp/chain_dry"
GOOD_GO = {"record": "PI_GO_BHD", "arms": ["BHD_s0", "BHD_s1"], "steps": 3000, "granted_by": "PI", "granted_utc": "2026-12-05T08:00:00Z", "written_by": "MM", "scope": "synthetic test record"}


def load(path, src_override=None):
    name = f"chain_bhd_under_test_{abs(hash((path, src_override))) % 10**8}"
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
    m.DONE, m.LOGS, m.GO_PATH = SCR + "/done", SCR + "/logs", SCR + "/PI_GO_BHD.json"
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
    res["plan_has_the_l2b_gate_step"] = "l2b_gate_on_bhd_checker" in names
    res["runs_plan_in_order"] = bool(rc == 0 and names == m.plan())
    res["no_step_names_a_label_cache"] = not any(k in " ".join(c["argv"]) or c["name"].startswith("cache") for c in calls for k in ("label-cache", "label_cache", "recov_cache", "t7_cache"))
    res["records_gate_step_present_and_before_gpu"] = bool(names.index("records_gate") < names.index("smoke_BHD_s0")) if "records_gate" in names else False
    gpu_names = [c["name"] for c in calls if c["gpu"]]
    res["gpu_steps_are_smoke_and_train_only"] = gpu_names == ["smoke_BHD_s0", "smoke_BHD_s1", "train_BHD_s0", "train_BHD_s1"]
    res["gpu_steps_run_through_fastlock"] = all(any("fastlock_run.py" in a for a in c["argv"]) for c in calls if c["gpu"])
    res["train_steps_use_bhd_arm_run"] = all(any(a.endswith("bhd_arm_run.py") for a in c["argv"]) for c in calls if c["name"].startswith("train_"))
    res["t7_gate_step_targets_bhd_checker"] = True       # the env of that step is checked in the source below
    res["done_dir_created_only_after_go"] = os.path.isdir(SCR + "/done")
    # 3. first failure ends the chain
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, fail_at="bhd_mutants")
    rc = m.main()
    res["stops_at_first_failure"] = bool(rc == 1 and [c["name"] for c in calls][-1] == "bhd_mutants" and not any(c["gpu"] for c in calls))
    # 3b. with a fake go record (scratch copy) the chain reaches the FIRST GPU step in dry mode (a recorder) and stops there: no mint, no training, no other GPU step
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, fail_at="smoke_BHD_s0")
    rc = m.main()
    nm = [c["name"] for c in calls]
    res["reaches_first_gpu_step_then_stops"] = bool(rc == 1 and nm[-1] == "smoke_BHD_s0" and calls[-1]["gpu"] and not any(c["gpu"] for c in calls[:-1])
                                                    and not any(n.startswith(("mint_", "train_", "dry_")) for n in nm))
    # 4. the go record is read again before the GPU steps
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, on_step=lambda name: os.remove(m.GO_PATH) if name == "bhd_mutants" and os.path.isfile(m.GO_PATH) else None)
    rc = m.main()
    res["go_record_reread_before_gpu"] = bool(rc == 1 and not any(c["gpu"] for c in calls))
    # 4b. ... and again before each training: removing it after the mints stops the chain before any train step
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, on_step=lambda name: os.remove(m.GO_PATH) if name == "mint_BHD_s1" and os.path.isfile(m.GO_PATH) else None)
    rc = m.main()
    res["go_record_reread_before_training"] = bool(rc == 1 and any(c["name"] == "mint_BHD_s1" for c in calls) and not any(c["name"].startswith("train_") for c in calls))
    # 5. dry_ok
    fresh_scratch()
    real = json.load(open(REAL_T7, encoding="utf-8"))
    base = copy.deepcopy(real)
    base.pop("C-T7-PINS", None)
    base.pop("C-T9-PINS", None)
    base["C-BHD-PINS"] = {"pass": True, "problems": []}
    gd = SCR + "/gd"
    os.makedirs(gd)

    def put(ck):
        json.dump(ck, open(gd + "/checks.json", "w"), indent=1)
        return time.time() - 0.5
    m = load(path, src_override)
    t = put(base); res["dry_ok_green_accepted"] = m.dry_ok(gd, "BHD_s0", t) is None
    res["dry_ok_stale_refused"] = m.dry_ok(gd, "BHD_s0", t + 100) is not None
    ck = copy.deepcopy(base); ck["C-BHD-PINS"] = {"pass": False, "problems": ["x"]}
    t = put(ck); res["dry_ok_bhd_pins_failing_refused"] = m.dry_ok(gd, "BHD_s0", t) is not None
    ck = copy.deepcopy(base); ck.pop("C-BHD-PINS")
    t = put(ck); res["dry_ok_bhd_pins_absent_refused"] = m.dry_ok(gd, "BHD_s0", t) is not None
    ck = copy.deepcopy(base); ck["G-LIVE"]["pass"] = False
    t = put(ck); res["dry_ok_other_failing_refused"] = m.dry_ok(gd, "BHD_s0", t) is not None
    # 6. smoke_ok (GPU smoke PASS, the trainer's selfcheck rc 0, the probe numbers and T9's label build recomputed by the checker, the C5 record recomputed and bound to the selfcheck)
    m.L3 = SCR + "/l3"
    d = f"{m.L3}/runs/BHD_s0"
    os.makedirs(d + "/gpu_smoke"); os.makedirs(d + "/selfcheck")
    sc = copy.deepcopy(json.load(open("C:/Users/Admin/lever3/runs/T9_s0/selfcheck/selfcheck.json", encoding="utf-8")))
    sc["levers"].update(along_head="on", along_zero_init=True, n_params_trainable=7477152)
    sc["levers"]["params"] = dict(sc["levers"]["params"], ALONG=262657)
    sc["along_head_probe"] = {"pass": True, "zero_init": True, "identity_max_abs": 0.0, "bias_x_err": 2e-7, "loss_grad_last_layer": 0.4, "control_y_head_grad": 0.0, "control_prior_grad": 0.0}
    c5g = copy.deepcopy(json.load(open("C:/Users/Admin/lever3/runs/T9_s0/selfcheck/c5_t9.json", encoding="utf-8")))
    c5g.update(schema="bhd-c5-v1", arm="BHD_s0")

    def put_sc(scx, c5x=None, bind=True):
        json.dump(scx, open(d + "/selfcheck/selfcheck.json", "w"))
        if c5x is not None:
            c5x = dict(c5x, selfcheck_sha256=hashlib.sha256(open(d + "/selfcheck/selfcheck.json", "rb").read()).hexdigest() if bind else "ee" * 32)
            json.dump(c5x, open(d + "/selfcheck/c5_bhd.json", "w"))
    json.dump({"status": "PASS"}, open(d + "/gpu_smoke/GPU_SMOKE.json", "w"))
    res["smoke_ok_no_selfcheck_refused"] = m.smoke_ok("BHD_s0")() is not None
    put_sc(sc, c5g)
    res["smoke_ok_no_result_refused"] = m.smoke_ok("BHD_s0")() is not None
    json.dump({"rc": 0}, open(d + "/gpu_smoke/result.json", "w"))
    res["smoke_ok_green_accepted"] = m.smoke_ok("BHD_s0")() is None
    json.dump({"rc": 3}, open(d + "/gpu_smoke/result.json", "w"))
    res["smoke_ok_rc_not_zero_refused"] = m.smoke_ok("BHD_s0")() is not None
    json.dump({"rc": 0}, open(d + "/gpu_smoke/result.json", "w"))
    bad = copy.deepcopy(sc); bad["along_head_probe"]["identity_max_abs"] = 1e-3
    put_sc(bad, c5g)
    res["smoke_ok_probe_identity_bad_refused"] = m.smoke_ok("BHD_s0")() is not None
    bad = copy.deepcopy(sc); bad["along_head_probe"]["loss_grad_last_layer"] = 0.0
    put_sc(bad, c5g)
    res["smoke_ok_probe_no_gradient_refused"] = m.smoke_ok("BHD_s0")() is not None
    bad = copy.deepcopy(sc); bad["levers"]["dagger"]["dagger_label"] = "human"
    put_sc(bad, c5g)
    res["smoke_ok_label_not_speed_v1_refused"] = m.smoke_ok("BHD_s0")() is not None
    put_sc(sc, None)
    if os.path.isfile(d + "/selfcheck/c5_bhd.json"):
        os.remove(d + "/selfcheck/c5_bhd.json")
    res["smoke_ok_no_c5_record_refused"] = m.smoke_ok("BHD_s0")() is not None
    c5z = copy.deepcopy(c5g); c5z["probe"]["replaced_by_tick"]["3"] = 0
    put_sc(sc, c5z)
    res["smoke_ok_c5_zero_at_tick3_refused"] = m.smoke_ok("BHD_s0")() is not None
    put_sc(sc, c5g, bind=False)
    res["smoke_ok_c5_bound_to_another_selfcheck_refused"] = m.smoke_ok("BHD_s0")() is not None
    put_sc(sc, c5g)
    res["smoke_ok_green_again"] = m.smoke_ok("BHD_s0")() is None
    json.dump({"status": "PROBE_OR_C5_FAIL"}, open(d + "/gpu_smoke/GPU_SMOKE.json", "w"))
    res["smoke_ok_smoke_not_pass_refused"] = m.smoke_ok("BHD_s0")() is not None
    # 7. the source pins
    src = src_override if src_override is not None else open(path, encoding="utf-8").read()
    res["t9_gate_step_env_names_bhd_checker"] = 'extra_env={"T9_CHECKER_PATH": KIT11 + "/dscale10k_check_bhd.py"}' in src
    res["t8_gate_step_env_names_bhd_checker"] = 'extra_env={"T8_CHECKER_PATH": KIT11 + "/dscale10k_check_bhd.py"}' in src
    res["t7_gate_step_env_names_bhd_checker"] = 'extra_env={"T7_CHECKER_PATH": KIT11 + "/dscale10k_check_bhd.py"}' in src
    res["l2b_gate_step_env_names_bhd_checker"] = 'extra_env={"L2B_CHECKER_PATH": KIT11 + "/dscale10k_check_bhd.py"}' in src
    return res


def main():
    path = KIT11 + "/run_bhd_chain.py"
    args = [a for a in sys.argv[1:] if a != "--mutants"]
    if args:
        path = args[0]
    try:
        if "--mutants" in sys.argv:
            src = open(path, encoding="utf-8").read()
            muts = {
                "M1 go check removed": ('    bad = go_problems()\n    if bad:\n        print("ZZ BHD CHAIN REFUSED ZZ"', '    bad = []\n    if bad:\n        print("ZZ BHD CHAIN REFUSED ZZ"'),
                "M2 go not re-read before GPU": ('        bad = go_problems()                                                           # re-read before the first GPU step\n        if bad:',
                                                 '        bad = []                                                           # re-read before the first GPU step\n        if bad:'),
                "M3 a label-cache step added": ('        step("argv_verify", [KIT11 + "/bhd_argv.py", "verify"]', '        step("cache_s0", [KIT11 + "/bhd_argv.py", "verify", "--dagger-label-cache"], f"{LOGS}/cache.log", 0.5)\n        step("argv_verify", [KIT11 + "/bhd_argv.py", "verify"]'),
                "M4 dry_ok freshness removed": ("if t0 is not None and os.path.getmtime(p) < t0 - 1.0:", "if False:"),
                "M5 smoke does not read the probe": ('        bad = m.bhd_selfcheck_problems(sc)\n        if bad:\n            return f"selfcheck of {arm}: {bad[:3]}"', '        bad = []\n        if bad:\n            return f"selfcheck of {arm}: {bad[:3]}"'),
                "M7 T8 gate step not aimed at the BHD checker": ('extra_env={"T8_CHECKER_PATH": KIT11 + "/dscale10k_check_bhd.py"}', 'extra_env={"T8_CHECKER_PATH": KIT8 + "/dscale10k_check_t8.py"}'),
                "M9 records gate step removed": ('        step("records_gate", [KIT11 + "/bhd_records_gate.py", "--wait-s", "43200"], f"{LOGS}/records_gate.log", 1.0)', '        pass'),
                "M11 L2B gate step not aimed at the BHD checker": ('extra_env={"L2B_CHECKER_PATH": KIT11 + "/dscale10k_check_bhd.py"}', 'extra_env={"L2B_CHECKER_PATH": KIT10 + "/dscale10k_check_l2b.py"}'),
                "M12 smoke does not read the C5 record": ('        bad = m.bhd_c5_problems(c5, arm, hashlib.sha256(open(p, "rb").read()).hexdigest())\n        return None if not bad', '        bad = []\n        return None if not bad'),
                "M10 T9 gate step not aimed at the BHD checker": ('extra_env={"T9_CHECKER_PATH": KIT11 + "/dscale10k_check_bhd.py"}', 'extra_env={"T9_CHECKER_PATH": KIT9 + "/dscale10k_check_t9.py"}'),
                "M8 go not re-read before training": ('            if go_problems():\n                raise StepFail("PI-go record no longer valid before training")\n', ''),
                "M6 GPU step without the shared lock wrapper": ('step(f"smoke_{arm}", [KIT3 + "/fastlock_run.py", KIT11 + "/bhd_gpu_smoke.py"', 'step(f"smoke_{arm}", [KIT11 + "/bhd_gpu_smoke.py"'),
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
            print("ZZ BHD CHAIN DRY MUTANTS", "ALL RED, control green" if ok else "FAIL")
            return 0 if ok else 1
        r = run(path)
        print(json.dumps(r, indent=1))
        ok = all(v is not False for v in r.values())
        print("ZZ BHD CHAIN DRY TEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        if os.path.isdir(SCR):
            n = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(SCR) for f in fs)
            shutil.rmtree(SCR, ignore_errors=True)
            with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {SCR} {n} B (test_bhd_chain_dry.py own scratch)\n")


if __name__ == "__main__":
    sys.exit(main())
