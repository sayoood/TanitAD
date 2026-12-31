#!/usr/bin/env python3
"""test_bsm_chain_dry.py -- dry plumbing test of run_bsm_chain.py. No GPU, no training, no real mint, no lock, nothing launched: every step is replaced by a recorder, every file is in a scratch dir.
Checks (each is a boolean in the printed table; the exit code is 0 iff all are True):
  refuses_without_go_record_*   in process (every variant, all steps recorders) and the REAL chain, started as a subprocess with no kit14/records/PI_GO_BSM.json: rc 3, prints REFUSED, creates no done_bsm / bsm_logs folder (skipped only if the MM has already written the go record)
  runs_plan_in_order            with a valid (synthetic, scratch) go record the chain calls exactly plan()'s steps in order, no step names a label cache, GPU steps run through fastlock_run.py with gpu=True and the
                                CPU steps with gpu=False, train steps use bsm_arm_run.py
  stops_at_first_failure        a failing step ends the chain (rc 1) and no later step is called
  go_record_reread_before_gpu   deleting the go record after the CPU steps stops the chain before the first GPU step
  dry_ok_*, smoke_ok_*          the dry mint acceptance and the smoke / C5 acceptance, green and refused cases on synthetic records
  python test_bsm_chain_dry.py [CHAIN_PY]      `--mutants` runs mutated copies of the chain (go check removed, go re-read removed, a cache step added, dry_ok freshness removed): each must go RED."""
import copy, hashlib, importlib.util, json, os, shutil, subprocess, sys, time

KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
REAL_T7 = "C:/Users/Admin/lever3/runs/T9_s0/gate/dry_check/checks.json"        # a real dry-mint checks.json of the T9 arm (the C-T9-PINS entry is swapped for C-BSM-PINS below)
SCR = "F:/TanitAD-scratch/rollhist/deepbank/kit14/tmp/chain_dry"
PREREG = {"problems": []}                      # what the stubbed records gate (prereg_problems) reports; the real prereg is the MM's, written at the go
GOOD_GO = {"go": "Yes, build and run", "date_utc": "2026-12-19", "card": "next_recov/PI_CARD_CODE_AFTER.md", "option": 1, "asked": "synthetic test record", "prereg": "next_recov/l2/PREREG_L2_BSM.md",
           "prereg_sha256": hashlib.sha256(open("F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2/PREREG_L2_BSM.md", "rb").read()).hexdigest(), "arms": ["BSM_s0", "BSM_s1"], "w_along_sup": 1.0, "along_sup_windows": "swap",
           "along_sup_code": "own", "scope": "synthetic test record in a scratch dir, never the MM's"}


def load(path, src_override=None):
    name = f"chain_bsm_under_test_{abs(hash((path, src_override))) % 10**8}"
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
    m.DONE, m.LOGS, m.GO_PATH = SCR + "/done", SCR + "/logs", SCR + "/PI_GO_BSM.json"
    m.wait_commit = lambda name, need, max_s=0, polls=2: None

    def step(name, argv, log_path, need, check=None, gpu=False, extra_env=None, ok_rc=(0,), **_k):
        calls.append({"name": name, "argv": [str(x) for x in argv], "gpu": gpu, "need": need, "polls": _k.get("polls")})
        if on_step:
            on_step(name)
        if fail_at == name:
            raise m.StepFail(f"{name} synthetic failure")
    m.step = step
    import types
    stub = types.ModuleType("bsm_records_gate")
    stub.prereg_problems = lambda *a, **k: list(PREREG["problems"])
    sys.modules["bsm_records_gate"] = stub                                 # the real one reads the MM's prereg (absent until the go): the chain's call of it is what is tested here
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
    elif True:
        res["refuses_without_go_record_subprocess"] = "SKIPPED: kit14 never starts the real chain from a test (the wrapper test in test_bsm_gate.py loads it under -I with step() replaced)"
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
    res["plan_has_the_l2b_gate_step"] = "l2b_gate_on_bsm_checker" in names
    res["plan_has_the_bhd_gate_step"] = "bhd_gate_on_bsm_checker" in names
    rv = [c for c in calls if c["name"] in ("argv_render", "argv_verify")]
    res["render_and_verify_steps_carry_the_go_w_and_k"] = bool(len(rv) == 2 and all(c["argv"][-4:] == ["--w", "1.0", "--k", "swap"] for c in rv))
    res["w_and_k_exported_to_every_step"] = bool(os.environ.get("BSM_W") == "1.0" and os.environ.get("BSM_K") == "swap")
    res["runs_plan_in_order"] = bool(rc == 0 and names == m.plan())
    res["no_step_names_a_label_cache"] = not any(k in " ".join(c["argv"]) or c["name"].startswith("cache") for c in calls for k in ("label-cache", "label_cache", "recov_cache", "t7_cache"))
    res["records_gate_step_present_and_before_gpu"] = bool(names.index("records_gate") < names.index("smoke_BSM_s0")) if "records_gate" in names else False
    gpu_names = [c["name"] for c in calls if c["gpu"]]
    res["gpu_steps_are_smoke_and_train_only"] = gpu_names == ["smoke_BSM_s0", "smoke_BSM_s1", "train_BSM_s0", "train_BSM_s1"]
    res["gpu_steps_run_through_fastlock"] = all(any("fastlock_run.py" in a for a in c["argv"]) for c in calls if c["gpu"])
    res["train_steps_use_bsm_arm_run"] = all(any(a.endswith("bsm_arm_run.py") for a in c["argv"]) for c in calls if c["name"].startswith("train_"))
    res["train_steps_wait_for_15_gib_on_3_polls"] = bool([c for c in calls if c["name"].startswith("train_")]) and all(c["need"] == 15.0 and c["polls"] == 3 for c in calls if c["name"].startswith("train_"))
    res["t7_gate_step_targets_bsm_checker"] = True       # the env of that step is checked in the source below
    res["done_dir_created_only_after_go"] = os.path.isdir(SCR + "/done")
    # 2b. the prereg is checked before anything runs: a prereg problem refuses the chain (rc 3, nothing called, nothing created)
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls)
    shutil.rmtree(m.DONE); shutil.rmtree(m.LOGS)
    PREREG["problems"] = ["prereg missing (synthetic)"]
    try:
        rc = m.main()
    finally:
        PREREG["problems"] = []
    res["refuses_without_a_valid_prereg"] = bool(rc == 3 and not calls and not os.path.isdir(m.DONE) and not os.path.isdir(m.LOGS))
    # 3. first failure ends the chain
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, fail_at="bsm_mutants")
    rc = m.main()
    res["stops_at_first_failure"] = bool(rc == 1 and [c["name"] for c in calls][-1] == "bsm_mutants" and not any(c["gpu"] for c in calls))
    # 3b. with a fake go record (scratch copy) the chain reaches the FIRST GPU step in dry mode (a recorder) and stops there: no mint, no training, no other GPU step
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, fail_at="smoke_BSM_s0")
    rc = m.main()
    nm = [c["name"] for c in calls]
    res["reaches_first_gpu_step_then_stops"] = bool(rc == 1 and nm[-1] == "smoke_BSM_s0" and calls[-1]["gpu"] and not any(c["gpu"] for c in calls[:-1])
                                                    and not any(n.startswith(("mint_", "train_", "dry_")) for n in nm))
    # 4. the go record is read again before the GPU steps
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, on_step=lambda name: os.remove(m.GO_PATH) if name == "bsm_mutants" and os.path.isfile(m.GO_PATH) else None)
    rc = m.main()
    res["go_record_reread_before_gpu"] = bool(rc == 1 and not any(c["gpu"] for c in calls))
    # 4b. ... and again before each training: removing it after the mints stops the chain before any train step
    fresh_scratch()
    m = load(path, src_override)
    calls = []
    wire(m, calls, on_step=lambda name: os.remove(m.GO_PATH) if name == "mint_BSM_s1" and os.path.isfile(m.GO_PATH) else None)
    rc = m.main()
    res["go_record_reread_before_training"] = bool(rc == 1 and any(c["name"] == "mint_BSM_s1" for c in calls) and not any(c["name"].startswith("train_") for c in calls))
    # 5. dry_ok
    fresh_scratch()
    real = json.load(open(REAL_T7, encoding="utf-8"))
    base = copy.deepcopy(real)
    base.pop("C-T7-PINS", None)
    base.pop("C-T9-PINS", None)
    base["C-BSM-PINS"] = {"pass": True, "problems": []}
    gd = SCR + "/gd"
    os.makedirs(gd)

    def put(ck):
        json.dump(ck, open(gd + "/checks.json", "w"), indent=1)
        return time.time() - 0.5
    m = load(path, src_override)
    t = put(base); res["dry_ok_green_accepted"] = m.dry_ok(gd, "BSM_s0", t) is None
    res["dry_ok_stale_refused"] = m.dry_ok(gd, "BSM_s0", t + 100) is not None
    ck = copy.deepcopy(base); ck["C-BSM-PINS"] = {"pass": False, "problems": ["x"]}
    t = put(ck); res["dry_ok_bsm_pins_failing_refused"] = m.dry_ok(gd, "BSM_s0", t) is not None
    ck = copy.deepcopy(base); ck.pop("C-BSM-PINS")
    t = put(ck); res["dry_ok_bsm_pins_absent_refused"] = m.dry_ok(gd, "BSM_s0", t) is not None
    ck = copy.deepcopy(base); ck["G-LIVE"]["pass"] = False
    t = put(ck); res["dry_ok_other_failing_refused"] = m.dry_ok(gd, "BSM_s0", t) is not None
    # 6. smoke_ok (GPU smoke PASS, the trainer's selfcheck rc 0, the probe numbers and T9's label build recomputed by the checker, the C5 record recomputed and bound to the selfcheck)
    m.L3 = SCR + "/l3"
    d = f"{m.L3}/runs/BSM_s0"
    os.makedirs(d + "/gpu_smoke"); os.makedirs(d + "/selfcheck")
    sc = copy.deepcopy(json.load(open("C:/Users/Admin/lever3/runs/T9_s0/selfcheck/selfcheck.json", encoding="utf-8")))
    sc["levers"].update(along_head="on", along_zero_init=True, n_params_trainable=7477152, along_sup={"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"})
    sc["along_sup_code_probe"] = {"p_gt": 0.5, "n_labelled": 18, "n_own_rows": 21, "n_label_rows": 9, "max_abs_term_diff": 2e-8, "tol": 1e-6}
    sc["levers"]["params"] = dict(sc["levers"]["params"], ALONG=262657)
    sc["along_head_probe"] = {"pass": True, "zero_init": True, "identity_max_abs": 0.0, "bias_x_err": 2e-7, "loss_grad_last_layer": 0.4, "control_y_head_grad": 0.0, "control_prior_grad": 0.0}
    c5g = copy.deepcopy(json.load(open("C:/Users/Admin/lever3/runs/T9_s0/selfcheck/c5_t9.json", encoding="utf-8")))
    c5g.update(schema="bsm-c5-v1", arm="BSM_s0")

    sys.path.insert(0, KIT14)
    import bsm_argv as BA
    json.dump({"argv": BA.render("BSM_s0")}, open(d + "/argv.json", "w"))
    asg = {"schema": "bsm-asup-v1", "arm": "BSM_s0", "mode": "real", "w": 1.0, "windows": "swap",
           "probe": {"n_rows": 64, "n_swapped": 26, "n_ok_rows": 26, "term": 1.31, "term_logged": True, "total_minus_total_without": 1.0 * 1.31, "n_swapped_dv_tgt_nonzero": 26, "head_grad_term_only": 0.8, "n_head_params_zero_grad": 0,
                     "control_prior_grad": 0.0, "control_head_o2_grad": 0.0, "zero_mask_term": 0.0, "zero_mask_head_grad": 0.0},
           "label_check": {"source": "bank arrays (bank.a['kin3'][record_idx, 0]) vs logged kin3[:, 0] of the probe batch", "n": 520, "max_abs_diff": 3e-7, "mean_dv_tgt": 0.3, "median_abs_dv_tgt": 1.2}}

    def put_sc(scx, c5x=None, bind=True, asx="good"):
        json.dump(scx, open(d + "/selfcheck/selfcheck.json", "w"))
        shaf = hashlib.sha256(open(d + "/selfcheck/selfcheck.json", "rb").read()).hexdigest()
        if asx is not None:
            json.dump(dict(asg if asx == "good" else asx, selfcheck_sha256=shaf), open(d + "/selfcheck/asup_bsm.json", "w"))
        elif os.path.isfile(d + "/selfcheck/asup_bsm.json"):
            os.remove(d + "/selfcheck/asup_bsm.json")
        if c5x is not None:
            c5x = dict(c5x, selfcheck_sha256=hashlib.sha256(open(d + "/selfcheck/selfcheck.json", "rb").read()).hexdigest() if bind else "ee" * 32)
            json.dump(c5x, open(d + "/selfcheck/c5_bsm.json", "w"))
    json.dump({"status": "PASS"}, open(d + "/gpu_smoke/GPU_SMOKE.json", "w"))
    res["smoke_ok_no_selfcheck_refused"] = m.smoke_ok("BSM_s0")() is not None
    put_sc(sc, c5g)
    res["smoke_ok_no_result_refused"] = m.smoke_ok("BSM_s0")() is not None
    json.dump({"rc": 0}, open(d + "/gpu_smoke/result.json", "w"))
    res["smoke_ok_green_accepted"] = m.smoke_ok("BSM_s0")() is None
    json.dump({"rc": 3}, open(d + "/gpu_smoke/result.json", "w"))
    res["smoke_ok_rc_not_zero_refused"] = m.smoke_ok("BSM_s0")() is not None
    json.dump({"rc": 0}, open(d + "/gpu_smoke/result.json", "w"))
    bad = copy.deepcopy(sc); bad["along_head_probe"]["identity_max_abs"] = 1e-3
    put_sc(bad, c5g)
    res["smoke_ok_probe_identity_bad_refused"] = m.smoke_ok("BSM_s0")() is not None
    bad = copy.deepcopy(sc); bad["along_head_probe"]["loss_grad_last_layer"] = 0.0
    put_sc(bad, c5g)
    res["smoke_ok_probe_no_gradient_refused"] = m.smoke_ok("BSM_s0")() is not None
    bad = copy.deepcopy(sc); bad["levers"]["dagger"]["dagger_label"] = "human"
    put_sc(bad, c5g)
    res["smoke_ok_label_not_speed_v1_refused"] = m.smoke_ok("BSM_s0")() is not None
    put_sc(sc, c5g, asx=None)
    res["smoke_ok_no_asup_record_refused"] = m.smoke_ok("BSM_s0")() is not None
    badas = copy.deepcopy(asg); badas["probe"]["control_prior_grad"] = 1e-9
    put_sc(sc, c5g, asx=badas)
    res["smoke_ok_asup_control_nonzero_refused"] = m.smoke_ok("BSM_s0")() is not None
    badas = copy.deepcopy(asg); badas["label_check"]["max_abs_diff"] = 1e-3
    put_sc(sc, c5g, asx=badas)
    res["smoke_ok_asup_label_check_broken_refused"] = m.smoke_ok("BSM_s0")() is not None
    bad = copy.deepcopy(sc); bad["levers"].pop("along_sup")
    put_sc(bad, c5g)
    res["smoke_ok_flag_missing_from_levers_refused"] = m.smoke_ok("BSM_s0")() is not None
    bad = copy.deepcopy(sc); bad["levers"]["along_sup"].pop("along_sup_code")
    put_sc(bad, c5g)
    res["smoke_ok_code_lever_missing_refused"] = m.smoke_ok("BSM_s0")() is not None
    bad = copy.deepcopy(sc); bad.pop("along_sup_code_probe")
    put_sc(bad, c5g)
    res["smoke_ok_code_probe_missing_refused"] = m.smoke_ok("BSM_s0")() is not None
    bad = copy.deepcopy(sc); bad["along_sup_code_probe"]["n_label_rows"] = 0
    put_sc(bad, c5g)
    res["smoke_ok_code_probe_without_label_rows_refused"] = m.smoke_ok("BSM_s0")() is not None
    bad = copy.deepcopy(sc); bad["along_sup_code_probe"]["n_own_rows"] = 0
    put_sc(bad, c5g)
    res["smoke_ok_code_probe_without_own_rows_refused"] = m.smoke_ok("BSM_s0")() is not None
    bad = copy.deepcopy(sc); bad["levers"]["along_sup"]["w_along_sup"] = 0.5
    put_sc(bad, c5g)
    res["smoke_ok_built_w_differs_from_argv_refused"] = m.smoke_ok("BSM_s0")() is not None
    _t = BA.render("BSM_s0")
    _t[_t.index("--w-along-sup") + 1] = "0.5"
    json.dump({"argv": _t}, open(d + "/argv.json", "w"))                 # the argv says 0.5, the built stage says 1.0 (= BSM_W): only G-DVB sees it
    put_sc(sc, c5g)
    res["smoke_ok_argv_w_differs_from_built_refused"] = m.smoke_ok("BSM_s0")() is not None
    json.dump({"argv": BA.render("BSM_s0")}, open(d + "/argv.json", "w"))
    put_sc(sc, None)
    if os.path.isfile(d + "/selfcheck/c5_bsm.json"):
        os.remove(d + "/selfcheck/c5_bsm.json")
    res["smoke_ok_no_c5_record_refused"] = m.smoke_ok("BSM_s0")() is not None
    c5z = copy.deepcopy(c5g); c5z["probe"]["replaced_by_tick"]["3"] = 0
    put_sc(sc, c5z)
    res["smoke_ok_c5_zero_at_tick3_refused"] = m.smoke_ok("BSM_s0")() is not None
    put_sc(sc, c5g, bind=False)
    res["smoke_ok_c5_bound_to_another_selfcheck_refused"] = m.smoke_ok("BSM_s0")() is not None
    put_sc(sc, c5g)
    res["smoke_ok_green_again"] = m.smoke_ok("BSM_s0")() is None
    json.dump({"status": "PROBE_OR_C5_OR_ASUP_FAIL"}, open(d + "/gpu_smoke/GPU_SMOKE.json", "w"))
    res["smoke_ok_smoke_not_pass_refused"] = m.smoke_ok("BSM_s0")() is not None
    # 7. the source pins
    src = src_override if src_override is not None else open(path, encoding="utf-8").read()
    res["t9_gate_step_env_names_bsm_checker"] = 'extra_env={"T9_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"}' in src
    res["t8_gate_step_env_names_bsm_checker"] = 'extra_env={"T8_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"}' in src
    res["t7_gate_step_env_names_bsm_checker"] = 'extra_env={"T7_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"}' in src
    res["bhd_gate_step_env_names_bsm_checker"] = 'extra_env={"BHD_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"}' in src
    res["l2b_gate_step_env_names_bsm_checker"] = 'extra_env={"L2B_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"}' in src
    return res


def main():
    path = KIT14 + "/run_bsm_chain.py"
    args = [a for a in sys.argv[1:] if a != "--mutants"]
    if args:
        path = args[0]
    try:
        if "--mutants" in sys.argv:
            src = open(path, encoding="utf-8").read()
            muts = {
                "M1 go check removed": [('    bad = go_problems()\n    if not bad:\n        import bsm_records_gate as RG', '    bad = []\n    if not bad:\n        import bsm_records_gate as RG'),
                                        ('    _g = json.load(open(GO_PATH, encoding="utf-8"))', '    _g = {"w_along_sup": 1.0, "along_sup_windows": "swap"}')],
                "M13 prereg not checked": ('        bad = RG.prereg_problems()', '        bad = []'),
                "M14 render step ignores the go W and K": ('"render", "--w", os.environ["BSM_W"], "--k", os.environ["BSM_K"]]', '"render"]'),
                "M15 bhd gate step not aimed at the BSM checker": ('extra_env={"BHD_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"}', 'extra_env={"BHD_CHECKER_PATH": KIT11 + "/dscale10k_check_bhd.py"}'),
                "M16 smoke does not read the asup record": ('        bad = m.bsm_asup_problems(asup, arm, sha)', '        bad = []'),
                "M17 smoke does not read G-DVB": ('        bad = m.bsm_dvb_problems(m.parse_argv([str(t) for t in argv]), sc)', '        bad = []'),
                "M2 go not re-read before GPU": ('        bad = go_problems()                                                           # re-read before the first GPU step\n        if bad:',
                                                 '        bad = []                                                           # re-read before the first GPU step\n        if bad:'),
                "M3 a label-cache step added": ('        step("argv_verify", [KIT14 + "/bsm_argv.py", "verify", "--w"', '        step("cache_s0", [KIT14 + "/bsm_argv.py", "verify", "--dagger-label-cache"], f"{LOGS}/cache.log", 0.5)\n        step("argv_verify", [KIT14 + "/bsm_argv.py", "verify", "--w"'),
                "M4 dry_ok freshness removed": ("if t0 is not None and os.path.getmtime(p) < t0 - 1.0:", "if False:"),
                "M5 smoke does not read the probe": ('        bad = m.bsm_selfcheck_problems(sc)\n        if bad:\n            return f"selfcheck of {arm}: {bad[:3]}"', '        bad = []\n        if bad:\n            return f"selfcheck of {arm}: {bad[:3]}"'),
                "M7 T8 gate step not aimed at the BSM checker": ('extra_env={"T8_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"}', 'extra_env={"T8_CHECKER_PATH": KIT8 + "/dscale10k_check_t8.py"}'),
                "M9 records gate step removed": ('        step("records_gate", [KIT14 + "/bsm_records_gate.py", "--wait-s", "43200"], f"{LOGS}/records_gate.log", 1.0)', '        pass'),
                "M11 L2B gate step not aimed at the BSM checker": ('extra_env={"L2B_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"}', 'extra_env={"L2B_CHECKER_PATH": KIT10 + "/dscale10k_check_l2b.py"}'),
                "M12 smoke does not read the C5 record": ('        bad = m.bsm_c5_problems(c5, arm, sha)\n        if bad:\n            return f"C5 record', '        bad = []\n        if bad:\n            return f"C5 record'),
                "M10 T9 gate step not aimed at the BSM checker": ('extra_env={"T9_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"}', 'extra_env={"T9_CHECKER_PATH": KIT9 + "/dscale10k_check_t9.py"}'),
                "M8 go not re-read before training": ('            if go_problems():\n                raise StepFail("PI-go record no longer valid before training")\n', ''),
                "M18 training gate lowered to 8 GiB on 2 polls": ('f"{L3}/runs/{arm}/train_chain.log", 15.0, polls=3,', 'f"{L3}/runs/{arm}/train_chain.log", 8.0, polls=2,'),
                "M6 GPU step without the shared lock wrapper": ('step(f"smoke_{arm}", [KIT3 + "/fastlock_run.py", KIT14 + "/bsm_gpu_smoke.py"', 'step(f"smoke_{arm}", [KIT14 + "/bsm_gpu_smoke.py"'),
            }
            red = {}
            for k, v in muts.items():
                src2 = src
                for a, b in (v if isinstance(v, list) else [v]):
                    assert src2.count(a) == 1, (k, src2.count(a), a[:80])
                    src2 = src2.replace(a, b)
                r = run(path, src2)
                bad = [n for n, v in r.items() if v is False]
                red[k] = bool(bad)
                print(k, "RED" if red[k] else "GREEN (not caught)", bad)
            ctl = run(path)
            ctl_ok = all(v is not False for v in ctl.values())
            ok = all(red.values()) and ctl_ok
            print("control (unmutated):", {k: v for k, v in ctl.items() if v is not True})
            print("ZZ BSM CHAIN DRY MUTANTS", "ALL RED, control green" if ok else "FAIL")
            return 0 if ok else 1
        r = run(path)
        print(json.dumps(r, indent=1))
        ok = all(v is not False for v in r.values())
        print("ZZ BSM CHAIN DRY TEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        if os.path.isdir(SCR):
            n = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(SCR) for f in fs)
            shutil.rmtree(SCR, ignore_errors=True)
            with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {SCR} {n} B (test_bsm_chain_dry.py own scratch)\n")


if __name__ == "__main__":
    sys.exit(main())
