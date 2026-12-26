"""test_bhd_gate.py -- CPU, synthetic only (no GPU, no training, no real mint): the B-hd launch-gate kit (bhd_argv, patch_checker_bhd -> dscale10k_check_bhd, bhd_chk, bhd_evidence, bhd_arm_run, bhd_records_gate,
bhd_tree, run_bhd_chain). Run as a WHOLE FILE. Env BHD_CHECKER_PATH points the checker tests at another copy of the derived checker, BHD_ARM_RUN_PATH at another copy of bhd_arm_run.py (the mutant run:
run_bhd_mutants.py). Every mutant is compared with a green control computed in the same breath: the control must read [] and the mutant must not.
T6 / T7 / T8 / T9 / L2B behaviour of the derived checker is pinned two ways: (a) here, those arms read the same problems under the BHD checker as under kit10's L2B checker (and kit9's T9 checker); (b) the chain runs
kit7's, kit8's, kit9's and kit10's gate tests against the BHD checker (env T7_ / T8_ / T9_ / L2B_CHECKER_PATH)."""
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

sys.dont_write_bytecode = True
KIT11 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT10 = "F:/TanitAD-scratch/rollhist/deepbank/kit10"
KIT9 = "F:/TanitAD-scratch/rollhist/deepbank/kit9"
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
L3 = "C:/Users/Admin/lever3"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TREE_L2B = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
TREE_RECOV_F = "F:/TanitAD-scratch/rollhist/deepbank/tree_recov_f"
for p in (KIT11, KIT2, L3KIT):
    if p not in sys.path:
        sys.path.append(p)
import bhd_argv as LA  # noqa: E402

CHECKER_PATH = os.environ.get("BHD_CHECKER_PATH", KIT11 + "/dscale10k_check_bhd.py")
ARM_RUN_PATH = os.environ.get("BHD_ARM_RUN_PATH", KIT11 + "/bhd_arm_run.py")
SC_SHA = "ab" * 32


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def ck():
    return _load("chk_bhd_test", CHECKER_PATH)


@pytest.fixture(scope="module")
def ck9():
    return _load("chk_t9_ref", KIT9 + "/dscale10k_check_t9.py")


@pytest.fixture(scope="module")
def ckl():
    return _load("chk_l2b_ref", KIT10 + "/dscale10k_check_l2b.py")


@pytest.fixture(scope="module")
def l3chk():
    import l3_chk
    return l3_chk


@pytest.fixture(scope="module")
def AR():
    return _load("bhd_arm_run_test", ARM_RUN_PATH)


def argv_of(arm):
    return json.load(open(f"{L3}/runs/{arm}/argv.json"))["argv"]


def setf(t, f, v):
    t = list(t)
    t[t.index(f) + 1] = v
    return t


def drop(t, f):
    """t without flag f and its value"""
    i = t.index(f)
    return t[:i] + t[i + 2:]


def good_sc():
    """T9_s0's REAL selfcheck (label speed_v1 built, dagger_probe pass, T9's groups) + the head's levers, the head's parameter group and probe"""
    sc = copy.deepcopy(json.load(open(f"{L3}/runs/T9_s0/selfcheck/selfcheck.json")))
    sc["levers"]["along_head"] = "on"
    sc["levers"]["along_zero_init"] = True
    sc["levers"]["params"] = dict(sc["levers"]["params"], ALONG=262657)
    sc["levers"]["n_params_trainable"] = 7_477_152
    sc["along_head_probe"] = {"along": "on", "pass": True, "zero_init": True, "identity_max_abs": 0.0, "bias_x_err": 2.5e-7, "bias_x_at_6s": 1.9, "bias_y_max_abs": 0.0, "bias_p10_max_abs": 0.0,
                              "loss_grad_last_layer": 0.37, "control_y_head_grad": 0.0, "x_head_grad": 0.12, "control_prior_grad": 0.0}
    return sc


def good_l2b_sc():
    sc = copy.deepcopy(json.load(open(f"{L3}/runs/T6_s0/selfcheck/selfcheck.json")))
    sc["levers"]["along_head"] = "on"
    sc["levers"]["along_zero_init"] = True
    sc["levers"]["params"] = dict(sc["levers"]["params"], ALONG=262657)
    sc["levers"]["n_params_trainable"] = 7_477_152
    sc["along_head_probe"] = good_sc()["along_head_probe"]
    return sc


def good_c5(sha=SC_SHA, arm="BHD_s0"):
    """T9_s0's REAL per-tick reach record, re-labelled for the BHD schema / arm and bound to ``sha``"""
    c5 = copy.deepcopy(json.load(open(f"{L3}/runs/T9_s0/selfcheck/c5_t9.json")))
    c5.update(schema="bhd-c5-v1", arm=arm, selfcheck_sha256=sha)
    return c5


@pytest.fixture()
def world(ck):
    return {"ck": ck, "toks": LA.render("BHD_s0"), "pair": argv_of("T9_s0"), "sc": good_sc(), "c5": good_c5()}


def pins(w, toks=None, pair=None, root=TREE_L2B, sc="default", c5="default", sha=SC_SHA):
    return w["ck"].bhd_pins_problems(toks or w["toks"], pair or w["pair"], root, w["sc"] if sc == "default" else sc, "BHD_s0", w["c5"] if c5 == "default" else c5, sha)


# ------------------------------------------------------------------------------------------------ argv
def test_bhd_argv_selftest(capsys):
    assert LA.cmd_selftest() == 0
    out = capsys.readouterr().out
    assert "ZZ BHD ARGV SELFTEST PASS" in out and '"failed": []' in out


def test_bhd_argv_rendered_files_verify():
    for arm in LA.ARMS:
        assert LA.verify_one(arm, json.load(open(f"{KIT11}/records/arms/argv_{arm}.json"))["argv"]) == []
        t = LA.render(arm)
        assert LA.verify_one(arm, t) == [] and t[-2:] == ["--along-head", "on"]
        d = [(i, x) for i, (x, y) in enumerate(zip(t, argv_of(f"T9_s{arm[-1]}"))) if x != y]
        assert d == [(7, LA.out_path(arm))]
        assert t[t.index("--dagger-p") + 1] == "0.5" and t[t.index("--dagger-label") + 1] == "speed_v1" and "--dagger-label-cache" not in t


def test_checker_registers_bhd_and_requires_its_pins(ck):
    assert ck.RH_ARMS["BHD_s0"] == ("BHD", 0) and ck.RH_ARMS["BHD_s1"] == ("BHD", 1)
    for arm in ("BHD_s0", "BHD_s1"):
        r = ck.required_checks(arm, "B")
        assert "C-BHD-PINS" in r and "C-L2B-PINS" not in r and "C-T9-PINS" not in r and "C-T8-PINS" not in r and "C-T7-PINS" not in r
    for arm in ("T6_s0", "T7_s0", "T8_s0", "T9_s0", "L2B_s0"):
        assert "C-BHD-PINS" not in ck.required_checks(arm, "B")
    assert "BHD" in ck.L3_KINDS and ck.L3_STEPS["BHD"] == 3000


def test_t6_t7_t8_t9_l2b_behaviour_unchanged(ck, ck9, ckl, l3chk):
    for arm in ("D3K_s0", "D3K_s1", "D9K_s0", "D9K_s1", "T6_s0", "T6_s1", "T7_s0", "T7_s1", "T8_s0", "T8_s1", "T9_s0", "T9_s1", "L2B_s0", "L2B_s1"):
        assert ck.required_checks(arm, "B") == ckl.required_checks(arm, "B"), arm
    for arm in ("D3K_s0", "T6_s0", "T7_s0", "T8_s1", "T9_s0", "T9_s1"):
        assert ck.required_checks(arm, "B") == ck9.required_checks(arm, "B"), arm
    for arm, seed in (("T6_s0", 0), ("T6_s1", 1), ("T7_s0", 0), ("T8_s1", 1), ("T9_s0", 0), ("T9_s1", 1), ("D3K_s0", 0), ("L2B_s0", 0)):
        base, tmpl = l3chk.mapped_base(L3), l3chk.mapped_u_template(seed, L3)
        toks = argv_of(arm)
        muts = [toks, setf(toks, "--dagger-p", "0.3"), setf(toks, "--lr", "2e-4"), toks + ["--dagger-label", "speed_v1"], toks + ["--along-head", "on"], setf(toks, "--dagger-bank", f"{L3}/bank/s{seed}")]
        for m in muts:
            assert ck.rh_argv_problems(base, tmpl, m, arm, "causal_g1x") == ckl.rh_argv_problems(base, tmpl, m, arm, "causal_g1x"), (arm, m[-3:])
    for a, b, arm in (("T6_s0", "D3K_s0", "T6_s0"), ("T7_s0", "T6_s0", "T7_s0"), ("T8_s0", "T6_s0", "T8_s0"), ("T9_s0", "T8_s0", "T9_s0")):
        assert ck.l3_pair_problems(argv_of(a), argv_of(b), arm, "causal_g1x") == ckl.l3_pair_problems(argv_of(a), argv_of(b), arm, "causal_g1x") == []
    assert ck.T7_TREE_PINS == ck9.T7_TREE_PINS and ck.T9_P == ck9.T9_P == "0.5" and ck.T8_P == "0.1" and ck.DATA_BIND_FLAGS == ck9.DATA_BIND_FLAGS
    assert ck.L2B_TREE_PINS == ckl.L2B_TREE_PINS and ck.L2B_BANK == ckl.L2B_BANK
    assert ck.t9_argv_pins(ck.parse_argv(argv_of("T9_s0")), 0) == ck9.t9_argv_pins(ck9.parse_argv(argv_of("T9_s0")), 0) == []
    assert ck.l2b_selfcheck_problems(good_l2b_sc()) == ckl.l2b_selfcheck_problems(good_l2b_sc()) == []          # L2B's own selfcheck rule is unchanged by the new default parameters
    sc = good_l2b_sc()
    sc["levers"]["dagger_label"] = "speed_v1"
    assert ck.l2b_selfcheck_problems(sc) and ckl.l2b_selfcheck_problems(sc)                                      # ... and still refuses a label


def test_c_argv_green_and_mutants(ck, l3chk, world):
    base, tmpl = l3chk.mapped_base(L3), l3chk.mapped_u_template(0, L3)
    w = world
    assert ck.rh_argv_problems(base, tmpl, w["toks"], "BHD_s0", "causal_g1x") == []
    t = w["toks"]
    muts = {
        "t9_argv_under_bhd_name": w["pair"], "head_off": setf(t, "--along-head", "off"), "head_missing": t[:-2], "head_value_other": setf(t, "--along-head", "true"),
        "dose_0.1": setf(t, "--dagger-p", "0.1"), "dose_0.3": setf(t, "--dagger-p", "0.3"), "label_missing": drop(t, "--dagger-label"), "label_human": setf(t, "--dagger-label", "human"),
        "cache_added": t + ["--dagger-label-cache", "x.npz"], "mode_added": t + ["--dagger-mode", "add"], "second_changed_flag": setf(t, "--lr", "2e-4"), "steps": setf(t, "--steps", "9000"),
        "lever3_bank": setf(t, "--dagger-bank", f"{L3}/bank/s0"), "out_is_t9": setf(t, "--out", f"{L3}/runs/T9_s0/train"), "extra_flag": t + ["--w-field", "2.0"],
    }
    for k, m in muts.items():
        assert ck.rh_argv_problems(base, tmpl, m, "BHD_s0", "causal_g1x"), f"mutant {k} was not refused by C-ARGV"


def test_c_rh_pair_green_and_mutants(ck, world):
    w = world
    assert ck.l3_pair_problems(w["toks"], w["pair"], "BHD_s0", "causal_g1x") == []
    muts = {"pair_is_itself": w["toks"], "second_flag_differs": setf(w["pair"], "--lr", "2e-4"), "pair_is_d3k": argv_of("D3K_s0"), "pair_is_t6": argv_of("T6_s0"), "pair_is_t7": argv_of("T7_s0"),
            "pair_is_t8": argv_of("T8_s0"), "pair_other_seed": argv_of("T9_s1"), "pair_dose_edited": setf(w["pair"], "--dagger-p", "0.3"), "pair_label_edited": setf(w["pair"], "--dagger-label", "human"),
            "pair_already_has_head": w["toks"][:7] + [LA.out_path("BHD_s1")] + w["toks"][8:]}
    for k, m in muts.items():
        assert ck.l3_pair_problems(w["toks"], m, "BHD_s0", "causal_g1x"), f"pair mutant {k} was not refused"
    assert ck.l3_pair_problems(w["toks"] + ["--dagger-label-cache", "x.npz"], w["pair"], "BHD_s0", "causal_g1x")
    assert ck.l3_pair_problems(setf(w["toks"], "--seed", "9"), w["pair"], "BHD_s0", "causal_g1x")
    assert ck.l3_pair_problems(w["toks"][:-2], w["pair"], "BHD_s0", "causal_g1x"), "an arm without the head flag was not refused by the pair"
    assert ck.bhd_pair_problems(w["toks"], argv_of("T6_s0"), "BHD_s0", "causal_g1x"), "T6 as the BHD pair was not refused by the BHD pair rule"


# ------------------------------------------------------------------------------------------------ C-BHD-PINS
def test_pins_green(world):
    assert pins(world) == []


def test_pins_mutants_argv_bank(world):
    w = world
    assert pins(w) == []
    t = w["toks"]
    assert pins(w, toks=w["pair"]), "T9's argv under the BHD name was not refused"
    assert pins(w, toks=setf(t, "--along-head", "off")) and pins(w, toks=t[:-2]) and pins(w, toks=setf(t, "--along-head", "yes"))
    for dose in ("0.05", "0.1", "0.3", "1.0"):
        assert pins(w, toks=setf(t, "--dagger-p", dose)), dose
    assert pins(w, toks=drop(t, "--dagger-label")), "label missing was not refused"
    assert pins(w, toks=setf(t, "--dagger-label", "human")) and pins(w, toks=setf(t, "--dagger-label", "recov_v1"))
    assert pins(w, toks=t + ["--dagger-label-cache", "x.npz"]) and pins(w, toks=t + ["--dagger-mode", "add"])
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
    assert pins(w, root=TREE_RECOV_F), "tree_recov(_f) under the BHD name was not refused"
    for i, rel in enumerate(rels):
        assert pins(w, root=make(f"mut{i}/tree_l2b", mutate=rel)), f"{rel} edited was not refused"


def test_pins_ticks_pin(ck, world, tmp_path):
    assert ck.t6_ticks_problems("C:/Users/Admin/deepbank/bank/s0", "BHD") == []
    d = tmp_path / "b"
    d.mkdir()
    b = json.load(open("C:/Users/Admin/deepbank/bank/s0/bank.json"))
    b["common"]["ticks"] = [1, 2]
    json.dump(b, open(d / "bank.json", "w"))
    assert ck.t6_ticks_problems(str(d), "BHD")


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
        "hyg_along_missing": lambda s: s["levers"]["params"].pop("ALONG"), "hyg_along_262656": lambda s: s["levers"]["params"].update(ALONG=262656),
        "hyg_base_group_plus1": lambda s: s["levers"]["params"].update(S=1321738), "hyg_n_trainable_is_base": lambda s: s["levers"].update(n_params_trainable=7_214_495),
        "hyg_extra_group": lambda s: s["levers"]["params"].update(EXTRA=1), "hyg_params_missing": lambda s: s["levers"].pop("params"),
        "hyg_n_trainable_plus1": lambda s: s["levers"].update(n_params_trainable=7_477_153), "hyg_along_bool": lambda s: s["levers"]["params"].update(ALONG=True),
        "label_human_built": lambda s: s["levers"]["dagger"].update(dagger_label="human"),
        "label_cache_built": lambda s: s["levers"]["dagger"].update(dagger_label_cache="x.npz"),
        "label_record_wrong": lambda s: s["info"]["dagger"]["speed_label"].update(label="recov_v1"),
        "label_record_has_cache_block": lambda s: s["info"]["dagger"]["speed_label"].update(label_cache={"x": 1}),
        "eligibility_changed": lambda s: s["info"]["dagger"]["speed_label"].update(n_eligible_after=s["info"]["dagger"]["speed_label"]["n_eligible"] - 1),
        "nothing_emitted": lambda s: s["info"]["dagger"]["speed_label"].update(n_emitted=0),
        "dagger_probe_not_pass": lambda s: s["dagger_probe"].update({"pass": False}),
        "label_rows_changed_zero": lambda s: s["dagger_probe"].update(rl_label_rows_changed=0),
    }
    for k, f in cases.items():
        assert mut(f), f"selfcheck mutant {k} was not refused"
    sc = good_sc()
    sc["along_head_probe"].update({"pass": True, "identity_max_abs": 3e-3})
    assert pins(w, sc=sc), "a record whose own pass is true but whose numbers read bad was not refused"


def test_t9_groups_constants_are_t9s_own_measured_numbers(ck):
    for s in (0, 1):
        lev = json.load(open(f"{L3}/runs/T9_s{s}/selfcheck/selfcheck.json"))["levers"]
        assert lev["params"] == ck.BHD_BASE_GROUPS and lev["n_params_trainable"] == ck.BHD_BASE_N_TRAINABLE == 7_214_495
        rec = json.load(open(f"{KIT9}/records/arms/T9_s{s}/selfcheck.json"))["levers"]
        assert rec["params"] == ck.BHD_BASE_GROUPS and rec["n_params_trainable"] == 7_214_495
    assert ck.BHD_N_TRAINABLE == 7_477_152 and ck.L2B_ALONG_PARAMS == 262_657


def test_c5_record_required_and_recomputed(world):
    w = world
    assert pins(w) == []
    assert pins(w, c5=None), "no C5 record was not refused"
    cases = {
        "schema": lambda c: c.update(schema="t9-c5-v1"), "arm": lambda c: c.update(arm="BHD_s1"), "label": lambda c: c.update(label="human"),
        "bound_to_another_selfcheck": lambda c: c.update(selfcheck_sha256="ee" * 32), "tick1_zero": lambda c: c["probe"]["replaced_by_tick"].update({"1": 0}),
        "tick2_zero": lambda c: c["probe"]["replaced_by_tick"].update({"2": 0}), "tick3_zero": lambda c: c["probe"]["replaced_by_tick"].update({"3": 0}),
        "tick3_missing": lambda c: c["probe"]["replaced_by_tick"].pop("3"), "probe_no_steps": lambda c: c["probe"].update(steps=0), "probe_p_half": lambda c: c["probe"].update(p=0.5),
        "sums_disagree": lambda c: c["consistency"].update(sum_replaced_by_tick=c["consistency"]["sum_replaced_by_tick"] + 1), "sums_zero": lambda c: c["consistency"].update(sum_n_label_replaced=0, sum_replaced_by_tick=0),
        "selfcheck_not_ok": lambda c: c.update(selfcheck_ok=False),
    }
    for k, f in cases.items():
        c5 = good_c5()
        f(c5)
        assert pins(w, c5=c5), f"C5 mutant {k} was not refused"
    c5 = good_c5()
    c5["pass"] = True
    c5["probe"]["replaced_by_tick"]["3"] = 0
    assert pins(w, c5=c5), "a C5 record whose own pass is true but whose counts read zero was not refused"


def test_share_rule_pure(ck):
    assert ck.bhd_share_problems({"dagger_label_replaced": 74878, "dagger_rows": 191664}) == []
    assert ck.bhd_share_problems({"dagger_label_replaced": 10, "dagger_rows": 191664})
    assert ck.bhd_share_problems({"dagger_label_replaced": 0, "dagger_rows": 100}) and ck.bhd_share_problems({}) and ck.bhd_share_problems(None)


def test_token_requires_the_bhd_pins(ck):
    src = open(CHECKER_PATH, encoding="utf-8").read()
    assert 'put("C-BHD-PINS"' in src and "REQUIRED_BHD" in src and "if kind == \"BHD\":" in src
    assert src.count("bhd_pins_problems(") >= 2


# ------------------------------------------------------------------------------------------------ the arm runner (C3 + the share rule)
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
    assert AR.c3_problems_from(sd, opt, names) == []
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


def _good_summary():
    return {"done": True, "steps": 3000, "along_head": "on", "dagger_label_replaced": 74878, "dagger_n": 76885, "dagger_rows": 191664,
            "selfcheck": {"info": {"dagger": {"speed_label": {"label": "speed_v1", "n_eligible": 100, "n_eligible_after": 100}}}}}


def test_run_record_check(AR, tmp_path):
    root = str(tmp_path).replace("\\", "/")
    d = f"{root}/runs/BHD_s0/train"
    os.makedirs(d)
    names = ["a.weight", "along_head.0.weight", "along_head.2.weight"]
    ckd = {"model": {"along_head.2.weight": _T(True)}, "opt": {"state": {0: {}, 1: {}, 2: {}}, "param_groups": [{"params": [0, 1, 2]}]}, "names": names}
    open(f"{d}/ckpt_last.pt", "wb").write(b"x")
    good = _good_summary()
    json.dump(good, open(f"{d}/summary.json", "w"))
    assert AR.run_record_problems("BHD_s0", root, ck_loader=lambda p: ckd) == []
    for k, v in (("done", False), ("steps", 2999), ("along_head", "off"), ("along_head", None), ("dagger_label_replaced", 0), ("dagger_n", 0), ("dagger_label_replaced", 1000), ("dagger_rows", 0)):
        m = {**good, k: v}
        json.dump(m, open(f"{d}/summary.json", "w"))
        assert AR.run_record_problems("BHD_s0", root, ck_loader=lambda p: ckd), f"run record with {k}={v!r} was not a FAIL"
    for sl in ({"label": "human", "n_eligible": 100, "n_eligible_after": 100}, {"label": "speed_v1", "n_eligible": 100, "n_eligible_after": 99},
               {"label": "speed_v1", "n_eligible": 100, "n_eligible_after": 100, "label_cache": {}}, {}):
        m = {**good, "selfcheck": {"info": {"dagger": {"speed_label": sl}}}}
        json.dump(m, open(f"{d}/summary.json", "w"))
        assert AR.run_record_problems("BHD_s0", root, ck_loader=lambda p: ckd), f"run record with label block {sl} was not a FAIL"
    json.dump(good, open(f"{d}/summary.json", "w"))
    bad = {**ckd, "model": {"along_head.2.weight": _T(False)}}
    assert AR.run_record_problems("BHD_s0", root, ck_loader=lambda p: bad), "a zero last weight was not a FAIL"
    bad = {**ckd, "opt": {"state": {0: {}, 1: {}}, "param_groups": [{"params": [0, 1, 2]}]}}
    assert AR.run_record_problems("BHD_s0", root, ck_loader=lambda p: bad), "a head parameter without optimiser state was not a FAIL"
    bad = {**ckd, "strict_problems": ["unexpected key"]}
    assert AR.run_record_problems("BHD_s0", root, ck_loader=lambda p: bad), "a strict-load failure was not a FAIL"
    os.remove(f"{d}/ckpt_last.pt")
    assert AR.run_record_problems("BHD_s0", root, ck_loader=lambda p: ckd), "no checkpoint was not a FAIL"
    os.remove(f"{d}/summary.json")
    assert AR.run_record_problems("BHD_s0", root)


def test_arm_runner_share_rule_pure(AR):
    assert AR.share_problems({"dagger_label_replaced": 74878, "dagger_rows": 191664}) == [] and AR.SHARE_MIN == 0.30
    assert AR.share_problems({"dagger_label_replaced": 5, "dagger_rows": 191664}) and AR.share_problems({})


def test_strict_load_is_real_on_a_trained_head_checkpoint(AR):
    """the real strict load on read_tree_l2b's model, with L2B_s0's trained checkpoint (it carries the head): it loads; one missing a head key, or with an extra key, does not"""
    import torch
    ck = torch.load(f"{L3}/runs/L2B_s0/train/ckpt_last.pt", map_location="cpu", weights_only=False)
    names, bad = AR.c3_build(ck)
    assert bad == [] and any(n.startswith("along_head.") for n in names)
    sd = dict(ck["model"])
    sd.pop("along_head.2.weight")
    _, bad = AR.c3_build({**ck, "model": sd})
    assert bad, "a checkpoint missing a head key loaded strictly"
    _, bad = AR.c3_build({**ck, "model": {**ck["model"], "extra.weight": torch.zeros(1)}})
    assert bad, "a checkpoint with an unexpected key loaded strictly"
    assert AR.c3_problems_from(ck["model"], ck["opt"], names) == [], "the arm runner's C3 reads L2B_s0's real checkpoint as a failure"


def test_read_tree_model_file_is_tree_l2bs(AR):
    rel = "stack/tanitad/models/v8f_mini.py"
    a = hashlib.sha256(open(f"{AR.TREE}/{rel}", "rb").read()).hexdigest()
    b = hashlib.sha256(open(f"{AR.READ_TREE}/{rel}", "rb").read()).hexdigest()
    assert a == b == "976803aeb83fd8957e5fe83da087b72001779f5741ee8f2faea76009db88e25a"


# ------------------------------------------------------------------------------------------------ records (kit10's, in place), evidence, tree, go record, chain
def test_records_gate(tmp_path):
    import bhd_records_gate as RG
    d = str(tmp_path)
    assert RG.problems(d, msha="c81acc5a" + "0" * 56, tree_ok=None)                                 # nothing there: refused
    msha = "c81acc5a" + "0" * 56
    good = {"gsuite_l2b.json": {"pass": True, "new_tree_manifest_sha256": msha, "n_regressions": 0, "new_test_failures": [], "missing_in_new": [], "regression_arm": {"reads_as_regression": True}, "written_by": "l2b_suite.py compare"},
            "geval_l2b.json": {"pass": True, "tree_manifest_sha256": msha}, "gckpt_l2b.json": {"pass": True, "tree_manifest_sha256": msha}}
    for k, v in good.items():
        json.dump(v, open(f"{d}/{k}", "w"))
    assert RG.problems(d, msha=msha, tree_ok=None) == []
    assert RG.problems(d, msha="d" + msha[1:], tree_ok=None), "a manifest that is not c81acc5a... was not refused"
    for k in good:
        for edit in ({"pass": False}, {("new_" if k.startswith("gs") else "") + "tree_manifest_sha256": "x" * 64}):
            json.dump({**good[k], **edit}, open(f"{d}/{k}", "w"))
            assert RG.problems(d, msha=msha, tree_ok=None), (k, edit)
        json.dump(good[k], open(f"{d}/{k}", "w"))
    for edit in ({"n_regressions": 1}, {"new_test_failures": ["x"]}, {"missing_in_new": ["x"]}, {"regression_arm": {"reads_as_regression": False}}, {"written_by": "hand"}):
        json.dump({**good["gsuite_l2b.json"], **edit}, open(f"{d}/gsuite_l2b.json", "w"))
        assert RG.problems(d, msha=msha, tree_ok=None), edit
    json.dump(good["gsuite_l2b.json"], open(f"{d}/gsuite_l2b.json", "w"))
    os.remove(f"{d}/gckpt_l2b.json")
    assert RG.problems(d, msha=msha, tree_ok=None)


def test_records_gate_reads_kit10_in_place_and_passes_on_the_real_records():
    import bhd_records_gate as RG
    assert RG.REC == "F:/TanitAD-scratch/rollhist/deepbank/kit10/records"
    assert not any(os.path.exists(f"{KIT11}/records/{fn}") for fn in RG.FILES.values()), "kit10's records must be read in place, not copied"
    r = json.load(open(f"{KIT11}/records/TREE_OK_BHD.json"))
    assert RG.problems(msha=r["manifest_sha256"], tree_ok=None) == [], "kit10's records do not name the tree_l2b manifest"


def _ev_cmd(out, recs=None):
    ue = f"{L3KIT}/inputs/records/dscale10k/gate/evidence_UE_s0.json"
    cmd = [PY, "-I", KIT11 + "/bhd_evidence.py", "--arm", "BHD_s0", "--tree", TREE_L2B, "--ue-evidence", ue, "--out", str(out)]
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
    r = json.load(open(KIT11 + "/records/TREE_OK_BHD.json"))
    assert r["ok"] is True and r["differing_files"] == r["expected_three"] and r["patch_check_rc"] == 0 and r["manifest_sha256"].startswith("c81acc5a")
    assert r["src"].endswith("/tree_recov_f") and r["manifest_sha256"] != r["src_manifest_sha256"]


def test_go_record_validation(tmp_path):
    import run_bhd_chain as CH
    good = {"record": "PI_GO_BHD", "arms": ["BHD_s0", "BHD_s1"], "steps": 3000, "granted_by": "PI", "granted_utc": "2026-12-09T08:00:00Z", "written_by": "MM", "scope": "GPU for the B-hd chain, shared lock"}
    p = str(tmp_path / "go.json")
    json.dump(good, open(p, "w"))
    assert CH.go_problems(p) == []
    assert CH.go_problems(str(tmp_path / "absent.json"))
    open(p, "w").write("not json")
    assert CH.go_problems(p)
    muts = {"arms_one": {"arms": ["BHD_s0"]}, "arms_other": {"arms": ["BHD_s0", "T9_s1"]}, "arms_reversed": {"arms": ["BHD_s1", "BHD_s0"]}, "steps": {"steps": 2000}, "written_by_agent": {"written_by": "agent"},
            "granted_by": {"granted_by": "MM"}, "bad_date": {"granted_utc": "yesterday"}, "future": {"granted_utc": "2099-01-01T00:00:00Z"}, "record": {"record": "PI_GO_L2B"}, "empty_scope": {"scope": " "}, "extra_key": {"x": 1}}
    for k, m in muts.items():
        json.dump({**good, **m}, open(p, "w"))
        assert CH.go_problems(p), f"go-record mutant {k} was accepted"
    json.dump({k: v for k, v in good.items() if k != "scope"}, open(p, "w"))
    assert CH.go_problems(p)


def test_chain_plan_and_go_check_first():
    import run_bhd_chain as CH
    names = CH.plan()
    assert names[0] == "tree_identity" and not any("cache" in n for n in names)
    assert [n for n in names if n.startswith("train_")] == ["train_BHD_s0", "train_BHD_s1"]
    assert names.index("records_gate") < names.index("smoke_BHD_s0") < names.index("dry_BHD_s0") < names.index("mint_BHD_s0") < names.index("train_BHD_s0")
    assert {"t7_gate_on_bhd_checker", "t8_gate_on_bhd_checker", "t9_gate_on_bhd_checker", "l2b_gate_on_bhd_checker", "bhd_mutants"} <= set(names)
    src = open(KIT11 + "/run_bhd_chain.py", encoding="utf-8").read()
    assert src.index("bad = go_problems()") < src.index("os.makedirs(DONE") < src.index('step("tree_identity"')
    assert CH.GO_PATH == KIT11 + "/records/PI_GO_BHD.json" and CH.DONE.endswith("/done_bhd") and CH.LOGS.endswith("/bhd_logs")
    for f in os.listdir(KIT11):
        if f.endswith(".py") and f not in ("test_bhd_gate.py", "test_bhd_chain_dry.py", "run_bhd_mutants.py"):
            t = open(os.path.join(KIT11, f), encoding="utf-8").read()
            assert "open(GO_PATH" not in t and 'PI_GO_BHD.json", "w"' not in t and "PI_GO_BHD.json', 'w'" not in t, f
            assert "PI_GO_BHD" not in t or f in ("run_bhd_chain.py", "patch_checker_bhd.py"), f"{f} mentions the go record"


def test_patched_checker_reproduces_byte_for_byte(tmp_path):
    out = str(tmp_path / "patch").replace("\\", "/")
    os.makedirs(out, exist_ok=True)
    src = open(KIT11 + "/patch_checker_bhd.py", encoding="utf-8").read().replace('DST = KIT11 + "/dscale10k_check_bhd.py"', f'DST = {out!r} + "/x.py"')
    p = out + "/p.py"
    open(p, "w", encoding="utf-8").write(src)
    r = subprocess.run([PY, "-I", p], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "16 replacements" in r.stdout
    if CHECKER_PATH == KIT11 + "/dscale10k_check_bhd.py":
        assert open(out + "/x.py", "rb").read() == open(CHECKER_PATH, "rb").read()
