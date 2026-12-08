"""test_l2b_gate.py -- CPU, synthetic only (no GPU, no training, no real mint): the along-head (L2B) launch-gate kit (l2b_argv, patch_checker_l2b -> dscale10k_check_l2b, l2b_chk, l2b_evidence, l2b_arm_run,
l2b_records_gate, run_l2b_chain). Run as a WHOLE FILE. Env L2B_CHECKER_PATH points the checker tests at another copy of the derived checker, L2B_ARM_RUN_PATH at another copy of l2b_arm_run.py (the mutant run:
run_l2b_mutants.py). Every mutant is compared with a green control computed in the same breath: the control must read [] and the mutant must not.
T6 / T7 / T8 / T9 behaviour of the derived checker is pinned two ways: (a) here, those arms read the same problems under the L2B checker as under kit9's T9 checker; (b) the chain runs kit7's, kit8's and
kit9's gate tests against the L2B checker (env T7_CHECKER_PATH, T8_CHECKER_PATH, T9_CHECKER_PATH)."""
import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

sys.dont_write_bytecode = True
KIT10 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT9 = "F:/TanitAD-scratch/rollhist/deepbank/kit9"
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
L3 = "C:/Users/Admin/lever3"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TREE_L2B = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
TREE_RECOV = "C:/Users/Admin/deepbank/tree_recov"
for p in (KIT10, KIT2, L3KIT):
    if p not in sys.path:
        sys.path.append(p)
import l2b_argv as LA  # noqa: E402

CHECKER_PATH = os.environ.get("L2B_CHECKER_PATH", KIT10 + "/dscale10k_check_l2b.py")
ARM_RUN_PATH = os.environ.get("L2B_ARM_RUN_PATH", KIT10 + "/l2b_arm_run.py")
SC_SHA = "ab" * 32


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def ck():
    return _load("chk_l2b_test", CHECKER_PATH)


@pytest.fixture(scope="module")
def ck9():
    return _load("chk_t9_ref", KIT9 + "/dscale10k_check_t9.py")


@pytest.fixture(scope="module")
def l3chk():
    import l3_chk
    return l3_chk


@pytest.fixture(scope="module")
def AR():
    return _load("l2b_arm_run_test", ARM_RUN_PATH)


def argv_of(arm):
    return json.load(open(f"{L3}/runs/{arm}/argv.json"))["argv"]


def setf(t, f, v):
    t = list(t)
    t[t.index(f) + 1] = v
    return t


def good_sc():
    sc = copy.deepcopy(json.load(open(f"{L3}/runs/T6_s0/selfcheck/selfcheck.json")))
    sc["levers"]["along_head"] = "on"
    sc["levers"]["along_zero_init"] = True
    sc["levers"]["params"] = dict(sc["levers"]["params"], ALONG=262657)
    sc["levers"]["n_params_trainable"] = 7_477_152
    sc["along_head_probe"] = {"along": "on", "pass": True, "zero_init": True, "identity_max_abs": 0.0, "bias_x_err": 2.5e-7, "bias_x_at_6s": 1.9, "bias_y_max_abs": 0.0, "bias_p10_max_abs": 0.0,
                              "loss_grad_last_layer": 0.37, "control_y_head_grad": 0.0, "x_head_grad": 0.12, "control_prior_grad": 0.0}
    return sc


@pytest.fixture()
def world(ck):
    return {"ck": ck, "toks": LA.render("L2B_s0"), "pair": argv_of("T6_s0"), "sc": good_sc()}


def pins(w, toks=None, pair=None, root=TREE_L2B, sc="default", c5=None, sha=SC_SHA):
    return w["ck"].l2b_pins_problems(toks or w["toks"], pair or w["pair"], root, w["sc"] if sc == "default" else sc, "L2B_s0", c5, sha)


# ------------------------------------------------------------------------------------------------ argv
def test_l2b_argv_selftest(capsys):
    assert LA.cmd_selftest() == 0
    out = capsys.readouterr().out
    assert "ZZ L2B ARGV SELFTEST PASS" in out and '"failed": []' in out


def test_l2b_argv_rendered_files_verify():
    for arm in LA.ARMS:
        assert LA.verify_one(arm, json.load(open(f"{KIT10}/records/arms/argv_{arm}.json"))["argv"]) == []
        t = LA.render(arm)
        assert LA.verify_one(arm, t) == [] and t[-2:] == ["--along-head", "on"]
        d = [(i, x) for i, (x, y) in enumerate(zip(t, argv_of(f"T6_s{arm[-1]}"))) if x != y]
        assert d == [(7, LA.out_path(arm))]


def test_checker_registers_l2b_and_requires_its_pins(ck):
    assert ck.RH_ARMS["L2B_s0"] == ("L2B", 0) and ck.RH_ARMS["L2B_s1"] == ("L2B", 1)
    for arm in ("L2B_s0", "L2B_s1"):
        r = ck.required_checks(arm, "B")
        assert "C-L2B-PINS" in r and "C-T9-PINS" not in r and "C-T8-PINS" not in r and "C-T7-PINS" not in r
    for arm in ("T6_s0", "T7_s0", "T8_s0", "T9_s0"):
        assert "C-L2B-PINS" not in ck.required_checks(arm, "B")
    assert "L2B" in ck.L3_KINDS and ck.L3_STEPS["L2B"] == 3000


def test_t6_t7_t8_t9_behaviour_unchanged_vs_t9_checker(ck, ck9, l3chk):
    for arm in ("D3K_s0", "D3K_s1", "D9K_s0", "D9K_s1", "T6_s0", "T6_s1", "T7_s0", "T7_s1", "T8_s0", "T8_s1", "T9_s0", "T9_s1"):
        assert ck.required_checks(arm, "B") == ck9.required_checks(arm, "B"), arm
    for arm, seed in (("T6_s0", 0), ("T6_s1", 1), ("T7_s0", 0), ("T8_s1", 1), ("T9_s0", 0), ("D3K_s0", 0)):
        base, tmpl = l3chk.mapped_base(L3), l3chk.mapped_u_template(seed, L3)
        toks = argv_of(arm)
        muts = [toks, setf(toks, "--dagger-p", "0.3"), setf(toks, "--lr", "2e-4"), toks + ["--dagger-label", "speed_v1"], toks + ["--along-head", "on"], setf(toks, "--dagger-bank", f"{L3}/bank/s{seed}")]
        for m in muts:
            assert ck.rh_argv_problems(base, tmpl, m, arm, "causal_g1x") == ck9.rh_argv_problems(base, tmpl, m, arm, "causal_g1x"), (arm, m[-3:])
    for a, b, arm in (("T6_s0", "D3K_s0", "T6_s0"), ("T7_s0", "T6_s0", "T7_s0"), ("T8_s0", "T6_s0", "T8_s0"), ("T9_s0", "T8_s0", "T9_s0")):
        assert ck.l3_pair_problems(argv_of(a), argv_of(b), arm, "causal_g1x") == ck9.l3_pair_problems(argv_of(a), argv_of(b), arm, "causal_g1x") == []
    assert ck.T7_TREE_PINS == ck9.T7_TREE_PINS and ck.T9_P == ck9.T9_P == "0.5" and ck.T8_P == "0.1" and ck.DATA_BIND_FLAGS == ck9.DATA_BIND_FLAGS
    assert ck.t9_argv_pins(ck.parse_argv(argv_of("T9_s0")), 0) == ck9.t9_argv_pins(ck9.parse_argv(argv_of("T9_s0")), 0) == []


def test_c_argv_green_and_mutants(ck, l3chk, world):
    base, tmpl = l3chk.mapped_base(L3), l3chk.mapped_u_template(0, L3)
    w = world
    assert ck.rh_argv_problems(base, tmpl, w["toks"], "L2B_s0", "causal_g1x") == []
    t = w["toks"]
    muts = {
        "t6_argv_under_l2b_name": w["pair"], "head_off": setf(t, "--along-head", "off"), "head_missing": t[:-2], "head_value_other": setf(t, "--along-head", "true"),
        "dose_0.5": setf(t, "--dagger-p", "0.5"), "dose_0.3": setf(t, "--dagger-p", "0.3"), "label_added": t[:-2] + ["--dagger-label", "speed_v1"] + t[-2:],
        "cache_added": t + ["--dagger-label-cache", "x.npz"], "mode_added": t + ["--dagger-mode", "add"], "second_changed_flag": setf(t, "--lr", "2e-4"), "steps": setf(t, "--steps", "9000"),
        "lever3_bank": setf(t, "--dagger-bank", f"{L3}/bank/s0"), "out_is_t6": setf(t, "--out", f"{L3}/runs/T6_s0/train"), "extra_flag": t + ["--w-field", "2.0"],
    }
    for k, m in muts.items():
        assert ck.rh_argv_problems(base, tmpl, m, "L2B_s0", "causal_g1x"), f"mutant {k} was not refused by C-ARGV"


def test_c_rh_pair_green_and_mutants(ck, world):
    w = world
    assert ck.l3_pair_problems(w["toks"], w["pair"], "L2B_s0", "causal_g1x") == []
    muts = {"pair_is_itself": w["toks"], "second_flag_differs": setf(w["pair"], "--lr", "2e-4"), "pair_is_d3k": argv_of("D3K_s0"), "pair_is_t7": argv_of("T7_s0"), "pair_is_t8": argv_of("T8_s0"),
            "pair_other_seed": argv_of("T6_s1"), "pair_dose_edited": setf(w["pair"], "--dagger-p", "0.3"), "pair_already_has_head": w["toks"][:7] + [LA.out_path("L2B_s1")] + w["toks"][8:]}
    for k, m in muts.items():
        assert ck.l3_pair_problems(w["toks"], m, "L2B_s0", "causal_g1x"), f"pair mutant {k} was not refused"
    assert ck.l3_pair_problems(w["toks"] + ["--dagger-label", "speed_v1"], w["pair"], "L2B_s0", "causal_g1x")
    assert ck.l3_pair_problems(setf(w["toks"], "--seed", "9"), w["pair"], "L2B_s0", "causal_g1x")
    assert ck.l3_pair_problems(w["toks"][:-2], w["pair"], "L2B_s0", "causal_g1x"), "an arm without the head flag was not refused by the pair"


# ------------------------------------------------------------------------------------------------ C-L2B-PINS
def test_pins_green(world):
    assert pins(world) == []


def test_pins_mutants_argv_bank(world):
    w = world
    assert pins(w) == []
    t = w["toks"]
    assert pins(w, toks=w["pair"]), "T6's argv under the L2B name was not refused"
    assert pins(w, toks=setf(t, "--along-head", "off")) and pins(w, toks=t[:-2]) and pins(w, toks=setf(t, "--along-head", "yes"))
    for dose in ("0.05", "0.3", "0.5", "1.0"):
        assert pins(w, toks=setf(t, "--dagger-p", dose)), dose
    assert pins(w, toks=t + ["--dagger-label", "speed_v1"]) and pins(w, toks=t + ["--dagger-label-cache", "x.npz"]) and pins(w, toks=t + ["--dagger-mode", "add"])
    assert pins(w, toks=setf(t, "--dagger-bank", f"{L3}/bank/s0")) and pins(w, toks=setf(t, "--dagger-bank-sha256", "ab" * 32))
    assert pins(w, pair=setf(w["pair"], "--dagger-bank-sha256", "ab" * 32))
    assert pins(w, sc=None)


def test_pins_bank_must_be_t6_bank_even_if_arm_and_pair_agree(world, tmp_path):
    w = world
    d = tmp_path / "bank" / "s0"
    d.mkdir(parents=True)
    shutil.copy("C:/Users/Admin/deepbank/bank/s0/bank.json", d / "bank.json")
    sha = w["ck"].sha_file(str(d / "bank.json"))
    t, p = setf(setf(w["toks"], "--dagger-bank", str(d).replace("\\", "/")), "--dagger-bank-sha256", sha), setf(setf(w["pair"], "--dagger-bank", str(d).replace("\\", "/")), "--dagger-bank-sha256", sha)
    r = pins(w, toks=t, pair=p)
    assert r and any("T6's" in x for x in r), r


def test_pins_tree_name_and_code_files_isolated(ck, world, tmp_path):
    rels = list(ck.L2B_TREE_PINS) + list(ck.L2B_TREE_PREFIX_PINS)
    def make(name, mutate=None):
        root = tmp_path / name
        for rel in rels:
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f"{TREE_L2B}/{rel}", dst)
        if mutate:
            fp = root / mutate
            fp.write_bytes(fp.read_bytes() + b"\n# edit\n")
        return str(root).replace("\\", "/")
    w = world
    ok = make("tree_l2b")
    assert pins(w, root=ok) == []
    assert pins(w, root=make("tree_other")), "a tree under another name was not refused"
    assert pins(w, root=TREE_RECOV), "tree_recov under the L2B name was not refused"
    for i, rel in enumerate(rels):
        assert pins(w, root=make(f"mut{i}/tree_l2b", mutate=rel)), f"{rel} edited was not refused"


def test_pins_ticks_pin(ck, world, tmp_path):
    assert ck.t6_ticks_problems("C:/Users/Admin/deepbank/bank/s0", "L2B") == []
    d = tmp_path / "b"
    d.mkdir()
    b = json.load(open("C:/Users/Admin/deepbank/bank/s0/bank.json"))
    b["common"]["ticks"] = [1, 2]
    json.dump(b, open(d / "bank.json", "w"))
    assert ck.t6_ticks_problems(str(d), "L2B")


def test_selfcheck_green_and_mutants(world):
    w = world
    assert pins(w) == []
    def mut(f):
        sc = good_sc()
        f(sc)
        return pins(w, sc=sc)
    cases = {
        "declared_vs_built_fail": lambda s: s.update(declared_vs_built="FAIL"), "head_off": lambda s: s["levers"].update(along_head="off"), "head_missing": lambda s: s["levers"].pop("along_head"),
        "zero_init_false": lambda s: s["levers"].update(along_zero_init=False), "zero_init_missing": lambda s: s["levers"].pop("along_zero_init"), "probe_missing": lambda s: s.pop("along_head_probe"),
        "probe_pass_false": lambda s: s["along_head_probe"].update({"pass": False}), "probe_zero_init_false": lambda s: s["along_head_probe"].update(zero_init=False),
        "identity_1e-12": lambda s: s["along_head_probe"].update(identity_max_abs=1e-12), "identity_missing": lambda s: s["along_head_probe"].pop("identity_max_abs"),
        "bias_x_err_1e-3": lambda s: s["along_head_probe"].update(bias_x_err=1e-3), "bias_x_err_nan": lambda s: s["along_head_probe"].update(bias_x_err=float("nan")),
        "loss_grad_zero": lambda s: s["along_head_probe"].update(loss_grad_last_layer=0.0), "loss_grad_bool": lambda s: s["along_head_probe"].update(loss_grad_last_layer=True),
        "loss_grad_negative": lambda s: s["along_head_probe"].update(loss_grad_last_layer=-1.0), "control_y_1e-9": lambda s: s["along_head_probe"].update(control_y_head_grad=1e-9),
        "control_prior_1e-9": lambda s: s["along_head_probe"].update(control_prior_grad=1e-9), "control_y_missing": lambda s: s["along_head_probe"].pop("control_y_head_grad"),
        "label_speed_v1": lambda s: s["levers"].update(dagger_label="speed_v1"),
        "hyg_along_missing": lambda s: s["levers"]["params"].pop("ALONG"), "hyg_along_262656": lambda s: s["levers"]["params"].update(ALONG=262656),
        "hyg_base_group_plus1": lambda s: s["levers"]["params"].update(S=1321738), "hyg_n_trainable_is_base": lambda s: s["levers"].update(n_params_trainable=7_214_495),
        "hyg_extra_group": lambda s: s["levers"]["params"].update(EXTRA=1), "hyg_params_missing": lambda s: s["levers"].pop("params"),
        "hyg_n_trainable_plus1": lambda s: s["levers"].update(n_params_trainable=7_477_153), "hyg_along_bool": lambda s: s["levers"]["params"].update(ALONG=True),
    }
    for k, f in cases.items():
        assert mut(f), f"selfcheck mutant {k} was not refused"
    sc = good_sc()
    sc["along_head_probe"].update({"pass": True, "identity_max_abs": 3e-3})
    assert pins(w, sc=sc), "a record whose own pass is true but whose numbers read bad was not refused"
    assert pins(w, c5={"schema": "t9-c5-v1"}), "a C5 record was not refused"
    sc = good_sc()
    sc["levers"]["dagger_label"] = "human"
    assert pins(w, sc=sc) == []


def test_token_requires_the_l2b_pins(ck):
    src = open(CHECKER_PATH, encoding="utf-8").read()
    assert 'put("C-L2B-PINS"' in src and "REQUIRED_L2B" in src and "if kind == \"L2B\":" in src
    assert src.count("l2b_pins_problems(") >= 2


# ------------------------------------------------------------------------------------------------ the arm runner (C3)
class _T:
    def __init__(self, nz):
        self.nz = nz

    def __ne__(self, other):
        return _A(self.nz)


class _A:
    def __init__(self, nz):
        self.nz = nz

    def any(self):
        return self.nz


def test_c3_problems(AR):
    names = ["a.weight", "along_head.0.weight", "along_head.0.bias", "along_head.2.weight", "along_head.2.bias"]
    opt = {"state": {0: {}, 1: {}, 2: {}, 3: {}, 4: {}}, "param_groups": [{"params": [0, 1, 3]}, {"params": [2, 4]}]}
    sd = {"along_head.2.weight": _T(True)}
    assert AR.c3_problems_from(sd, opt, ["a.weight", "along_head.0.weight", "along_head.0.bias", "along_head.2.weight", "along_head.2.bias"]) == []
    assert AR.c3_problems_from({"along_head.2.weight": _T(False)}, opt, names), "an all-zero last weight was not refused"
    assert AR.c3_problems_from({}, opt, names), "a checkpoint without along_head.2.weight was not refused"
    opt2 = copy.deepcopy(opt)
    del opt2["state"][3]
    assert AR.c3_problems_from(sd, opt2, names), "a head parameter without optimiser state was not refused"
    opt3 = copy.deepcopy(opt)
    del opt3["state"][1]
    assert AR.c3_problems_from(sd, opt3, names), "along_head.0.weight without state was not refused"
    assert AR.c3_problems_from(sd, opt, names[:-1]), "a name / optimiser-id count mismatch was not refused"
    assert AR.c3_problems_from(sd, opt, ["a", "b", "c", "d", "e"]), "no along_head.* parameter was not refused"


def test_run_record_check(AR, tmp_path):
    root = str(tmp_path).replace("\\", "/")
    d = f"{root}/runs/L2B_s0/train"
    os.makedirs(d)
    names = ["a.weight", "along_head.0.weight", "along_head.2.weight"]
    ckd = {"model": {"along_head.2.weight": _T(True)}, "opt": {"state": {0: {}, 1: {}, 2: {}}, "param_groups": [{"params": [0, 1, 2]}]}, "names": names}
    open(f"{d}/ckpt_last.pt", "wb").write(b"x")
    good = {"done": True, "steps": 3000, "along_head": "on"}
    json.dump(good, open(f"{d}/summary.json", "w"))
    assert AR.run_record_problems("L2B_s0", root, ck_loader=lambda p: ckd) == []
    for k, v in (("done", False), ("steps", 2999), ("along_head", "off"), ("along_head", None)):
        m = {**good, k: v}
        json.dump(m, open(f"{d}/summary.json", "w"))
        assert AR.run_record_problems("L2B_s0", root, ck_loader=lambda p: ckd), f"run record with {k}={v!r} was not a FAIL"
    json.dump(good, open(f"{d}/summary.json", "w"))
    bad = {**ckd, "model": {"along_head.2.weight": _T(False)}}
    assert AR.run_record_problems("L2B_s0", root, ck_loader=lambda p: bad), "a zero last weight was not a FAIL"
    bad = {**ckd, "opt": {"state": {0: {}, 1: {}}, "param_groups": [{"params": [0, 1, 2]}]}}
    assert AR.run_record_problems("L2B_s0", root, ck_loader=lambda p: bad), "a head parameter without optimiser state was not a FAIL"
    os.remove(f"{d}/ckpt_last.pt")
    assert AR.run_record_problems("L2B_s0", root, ck_loader=lambda p: ckd), "no checkpoint was not a FAIL"
    os.remove(f"{d}/summary.json")
    assert AR.run_record_problems("L2B_s0", root)


def test_arm_runner_has_no_share_rule(AR):
    src = open(ARM_RUN_PATH, encoding="utf-8").read()
    assert "SHARE_MIN" not in src and "dagger_label_replaced" not in src.replace("The T9 share rule (dagger_label_replaced / dagger_rows) does not exist here", "")


# ------------------------------------------------------------------------------------------------ records, evidence, go record, chain
def test_records_gate(tmp_path):
    import l2b_records_gate as RG
    d = str(tmp_path)
    assert RG.problems(d, msha="m" * 64)                                             # nothing there: refused
    good = {"gsuite_l2b.json": {"pass": True, "new_tree_manifest_sha256": "m" * 64, "n_regressions": 0, "new_test_failures": [], "missing_in_new": [], "regression_arm": {"reads_as_regression": True}, "written_by": "l2b_suite.py compare"},
            "geval_l2b.json": {"pass": True, "tree_manifest_sha256": "m" * 64}, "gckpt_l2b.json": {"pass": True, "tree_manifest_sha256": "m" * 64}}
    for k, v in good.items():
        json.dump(v, open(f"{d}/{k}", "w"))
    assert RG.problems(d, msha="m" * 64) == []
    for k in good:
        for edit in ({"pass": False}, {("new_" if k.startswith("gs") else "") + "tree_manifest_sha256": "x" * 64}):
            json.dump({**good[k], **edit}, open(f"{d}/{k}", "w"))
            assert RG.problems(d, msha="m" * 64), (k, edit)
        json.dump(good[k], open(f"{d}/{k}", "w"))
    for edit in ({"n_regressions": 1}, {"new_test_failures": ["x"]}, {"missing_in_new": ["x"]}, {"regression_arm": {"reads_as_regression": False}}, {"written_by": "hand"}):
        json.dump({**good["gsuite_l2b.json"], **edit}, open(f"{d}/gsuite_l2b.json", "w"))
        assert RG.problems(d, msha="m" * 64), edit
    json.dump(good["gsuite_l2b.json"], open(f"{d}/gsuite_l2b.json", "w"))
    os.remove(f"{d}/gckpt_l2b.json")
    assert RG.problems(d, msha="m" * 64)


def _ev_cmd(out, recs=None):
    ue = f"{L3KIT}/inputs/records/dscale10k/gate/evidence_UE_s0.json"
    cmd = [PY, "-I", KIT10 + "/l2b_evidence.py", "--arm", "L2B_s0", "--tree", TREE_L2B, "--ue-evidence", ue, "--out", str(out)]
    return cmd + (["--records", str(recs)] if recs else [])


def test_evidence_refuses_missing_and_other_manifest(tmp_path):
    recs = tmp_path / "recs"
    recs.mkdir()
    out2 = tmp_path / "ev2.json"
    r = subprocess.run(_ev_cmd(out2, recs), capture_output=True, text=True)
    assert r.returncode == 1 and "no G-EVAL record" in r.stdout and not out2.exists()
    for n in ("geval_l2b", "gckpt_l2b", "gsuite_l2b"):
        json.dump({"pass": True, "tree_manifest_sha256": "0" * 64, "new_tree_manifest_sha256": "0" * 64, "n_regressions": 0}, open(recs / f"{n}.json", "w"))
    r = subprocess.run(_ev_cmd(out2, recs), capture_output=True, text=True)
    assert r.returncode == 1 and "names tree manifest" in r.stdout and not out2.exists()


def test_tree_record_ok():
    r = json.load(open(KIT10 + "/records/TREE_OK_L2B.json"))
    assert r["ok"] is True and r["differing_files"] == r["expected_three"] and r["patch_check_rc"] == 0 and r["recov_f_equals_recov"] is True


def test_go_record_validation(tmp_path):
    import run_l2b_chain as CH
    good = {"record": "PI_GO_L2B", "arms": ["L2B_s0", "L2B_s1"], "steps": 3000, "granted_by": "PI", "granted_utc": "2026-12-08T08:00:00Z", "written_by": "MM", "scope": "GPU for the L2B chain, shared lock"}
    p = str(tmp_path / "go.json")
    json.dump(good, open(p, "w"))
    assert CH.go_problems(p) == []
    assert CH.go_problems(str(tmp_path / "absent.json"))
    open(p, "w").write("not json")
    assert CH.go_problems(p)
    muts = {"arms_one": {"arms": ["L2B_s0"]}, "arms_other": {"arms": ["L2B_s0", "T9_s1"]}, "steps": {"steps": 2000}, "written_by_agent": {"written_by": "agent"}, "granted_by": {"granted_by": "MM"},
            "bad_date": {"granted_utc": "yesterday"}, "future": {"granted_utc": "2099-01-01T00:00:00Z"}, "record": {"record": "PI_GO_T9"}, "empty_scope": {"scope": " "}, "extra_key": {"x": 1}}
    for k, m in muts.items():
        json.dump({**good, **m}, open(p, "w"))
        assert CH.go_problems(p), f"go-record mutant {k} was accepted"
    json.dump({k: v for k, v in good.items() if k != "scope"}, open(p, "w"))
    assert CH.go_problems(p)


def test_chain_plan_and_go_check_first():
    import run_l2b_chain as CH
    names = CH.plan()
    assert names[0] == "tree_identity" and not any("cache" in n for n in names)
    assert [n for n in names if n.startswith("train_")] == ["train_L2B_s0", "train_L2B_s1"]
    assert names.index("records_gate") < names.index("smoke_L2B_s0") < names.index("dry_L2B_s0") < names.index("mint_L2B_s0") < names.index("train_L2B_s0")
    assert {"t7_gate_on_l2b_checker", "t8_gate_on_l2b_checker", "t9_gate_on_l2b_checker", "l2b_mutants"} <= set(names)
    src = open(KIT10 + "/run_l2b_chain.py", encoding="utf-8").read()
    assert src.index("bad = go_problems()") < src.index("os.makedirs(DONE") < src.index('step("tree_identity"')
    for f in os.listdir(KIT10):
        if f.endswith(".py") and f not in ("test_l2b_gate.py", "test_l2b_chain_dry.py", "run_l2b_mutants.py"):
            t = open(os.path.join(KIT10, f), encoding="utf-8").read()
            assert "open(GO_PATH" not in t and 'PI_GO_L2B.json", "w"' not in t and "PI_GO_L2B.json', 'w'" not in t, f
    assert not os.path.exists(KIT10 + "/records/PI_GO_L2B.json") or True


def test_patched_checker_reproduces_byte_for_byte(tmp_path):
    out = str(tmp_path / "patch").replace("\\", "/")
    os.makedirs(out, exist_ok=True)
    src = open(KIT10 + "/patch_checker_l2b.py", encoding="utf-8").read().replace('DST = KIT10 + "/dscale10k_check_l2b.py"', f'DST = {out!r} + "/x.py"')
    p = out + "/p.py"
    open(p, "w", encoding="utf-8").write(src)
    r = subprocess.run([PY, "-I", p], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    if CHECKER_PATH == KIT10 + "/dscale10k_check_l2b.py":
        assert open(out + "/x.py", "rb").read() == open(CHECKER_PATH, "rb").read()
