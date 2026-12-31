"""test_bsm_gate.py -- CPU, synthetic only (no GPU, no training, no real mint): the B-s launch-gate kit (bsm_argv, patch_checker_bsm -> dscale10k_check_bsm, bsm_chk, bsm_evidence, bsm_arm_run, bsm_records_gate,
bsm_tree, run_bsm_chain). Run as a WHOLE FILE. Env BSM_CHECKER_PATH points the checker tests at another copy of the derived checker, BSM_ARM_RUN_PATH at another copy of bsm_arm_run.py (the mutant run:
run_bsm_mutants.py). Every mutant is compared with a green control computed in the same breath: the control must read [] and the mutant must not.
T6 / T7 / T8 / T9 / L2B / BHD behaviour of the derived checker is pinned two ways: (a) here, those arms read the same problems under the BSM checker as under kit10's L2B checker, kit9's T9 checker and kit11's BHD checker;
(b) the chain runs kit7's, kit8's, kit9's (shimmed in kit11), kit10's and kit11's gate tests against the BSM checker (env T7_ / T8_ / T9_ / L2B_ / BHD_CHECKER_PATH)."""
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
KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT10 = "F:/TanitAD-scratch/rollhist/deepbank/kit10"
KIT11 = "F:/TanitAD-scratch/rollhist/deepbank/kit11"
KIT9 = "F:/TanitAD-scratch/rollhist/deepbank/kit9"
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
L3 = "C:/Users/Admin/lever3"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TREE_L2B = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
TREE_BSM = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm"
TREE_BS = "F:/TanitAD-scratch/rollhist/deepbank/tree_bs"
KIT13 = "F:/TanitAD-scratch/rollhist/deepbank/kit13"
TREE_RECOV_F = "F:/TanitAD-scratch/rollhist/deepbank/tree_recov_f"
for p in (KIT14, KIT2, L3KIT):
    if p not in sys.path:
        sys.path.append(p)

CHECKER_PATH = os.environ.get("BSM_CHECKER_PATH", KIT14 + "/dscale10k_check_bsm.py")
ARM_RUN_PATH = os.environ.get("BSM_ARM_RUN_PATH", KIT14 + "/bsm_arm_run.py")
RG_PATH = os.environ.get("BSM_RECORDS_GATE_PATH", KIT14 + "/bsm_records_gate.py")
CHAIN_PATH = os.environ.get("BSM_CHAIN_PATH", KIT14 + "/run_bsm_chain.py")
EXTRA_KIT_FILE = os.environ.get("BSM_EXTRA_KIT_FILE", "")         # the mutant run: one more kit file to scan for a go-record writer
ARGV_PATH = os.environ.get("BSM_ARGV_PATH", KIT14 + "/bsm_argv.py")
TREE_PATH = os.environ.get("BSM_TREE_PATH", KIT14 + "/bsm_tree.py")
CMD_PATH = os.environ.get("BSM_CHAIN_CMD_PATH", KIT14 + "/run_bsm_chain.cmd")
SUITE_PATH = os.environ.get("BSM_SUITE_PATH", KIT14 + "/bsm_suite.py")
RECORDS_PATH = os.environ.get("BSM_RECORDS_PATH", KIT14 + "/bsm_records.py")
SC_SHA = "ab" * 32


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


LA = _load("la_bsm_argv", ARGV_PATH)


@pytest.fixture(scope="module")
def ck():
    return _load("chk_bsm_test", CHECKER_PATH)


@pytest.fixture(scope="module")
def ck9():
    return _load("chk_t9_ref", KIT9 + "/dscale10k_check_t9.py")


@pytest.fixture(scope="module")
def ckl():
    return _load("chk_l2b_ref", KIT10 + "/dscale10k_check_l2b.py")


@pytest.fixture(scope="module")
def ckh():
    return _load("chk_bhd_ref", KIT11 + "/dscale10k_check_bhd.py")


@pytest.fixture(scope="module")
def l3chk():
    import l3_chk
    return l3_chk


@pytest.fixture(scope="module")
def AR():
    return _load("bsm_arm_run_test", ARM_RUN_PATH)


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
    sc["levers"]["along_sup"] = {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}
    sc["along_sup_code_probe"] = {"p_gt": 0.5, "n_labelled": 18, "n_own_rows": 21, "n_label_rows": 9, "max_abs_term_diff": 2e-8, "tol": 1e-6}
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


def good_asup(sha=SC_SHA, arm="BSM_s0"):
    """a synthetic along_sup probe record in the shape bsm_asup.py writes (the real numbers come from the GPU smoke; here only the rules are exercised)"""
    return {"schema": "bsm-asup-v1", "arm": arm, "mode": "real", "selfcheck_sha256": sha, "w": 1.0, "windows": "swap",
            "probe": {"n_rows": 64, "n_swapped": 26, "n_ok_rows": 26, "term": 1.31, "term_logged": True, "total_minus_total_without": 1.0 * 1.31, "n_swapped_dv_tgt_nonzero": 26, "w": 1.0, "windows": "swap",
                      "head_grad_term_only": 0.8, "n_head_params_zero_grad": 0, "control_prior_grad": 0.0, "control_head_o2_grad": 0.0, "zero_mask_term": 0.0, "zero_mask_head_grad": 0.0},
            "label_check": {"source": "bank arrays (bank.a['kin3'][record_idx, 0]) vs logged kin3[:, 0] of the probe batch", "n": 520, "steps": 20, "max_abs_diff": 3e-7, "tol": 1e-5, "mean_dv_tgt": 0.31, "median_abs_dv_tgt": 1.2}}


def good_c5(sha=SC_SHA, arm="BSM_s0"):
    """T9_s0's REAL per-tick reach record, re-labelled for the BSM schema / arm and bound to ``sha``"""
    c5 = copy.deepcopy(json.load(open(f"{L3}/runs/T9_s0/selfcheck/c5_t9.json")))
    c5.update(schema="bsm-c5-v1", arm=arm, selfcheck_sha256=sha)
    return c5


@pytest.fixture()
def world(ck):
    return {"ck": ck, "toks": LA.render("BSM_s0"), "pair": argv_of("T9_s0"), "sc": good_sc(), "c5": good_c5(), "asup": good_asup()}


def pins(w, toks=None, pair=None, root=TREE_BSM, sc="default", c5="default", sha=SC_SHA, asup="default"):
    return w["ck"].bsm_pins_problems(toks or w["toks"], pair or w["pair"], root, w["sc"] if sc == "default" else sc, "BSM_s0", w["c5"] if c5 == "default" else c5, sha,
                                    w["asup"] if asup == "default" else asup)


# ------------------------------------------------------------------------------------------------ argv
def test_bsm_argv_selftest(capsys):
    assert LA.cmd_selftest() == 0
    out = capsys.readouterr().out
    assert "ZZ BSM ARGV SELFTEST PASS" in out and '"failed": []' in out


def test_bsm_argv_rendered_files_verify():
    for arm in LA.ARMS:
        assert LA.verify_one(arm, json.load(open(f"{KIT14}/records/arms/argv_{arm}.json"))["argv"]) == []
        t = LA.render(arm)
        assert LA.verify_one(arm, t) == [] and t[-8:] == ["--along-head", "on", "--w-along-sup", "1.0", "--along-sup-windows", "swap", "--along-sup-code", "own"]
        bs = argv_of(f"BS_s{arm[-1]}")
        d = [(i, x) for i, (x, y) in enumerate(zip(t, bs)) if x != y]
        assert d == [(7, LA.out_path(arm))] and len(t) == len(bs) + 2 and t[len(bs):] == ["--along-sup-code", "own"]
        assert t[t.index("--dagger-p") + 1] == "0.5" and t[t.index("--dagger-label") + 1] == "speed_v1" and "--dagger-label-cache" not in t


def test_checker_registers_bsm_and_requires_its_pins(ck):
    assert ck.RH_ARMS["BSM_s0"] == ("BSM", 0) and ck.RH_ARMS["BSM_s1"] == ("BSM", 1)
    for arm in ("BSM_s0", "BSM_s1"):
        r = ck.required_checks(arm, "B")
        assert "C-BSM-PINS" in r and "C-BHD-PINS" not in r and "C-L2B-PINS" not in r and "C-T9-PINS" not in r and "C-T8-PINS" not in r and "C-T7-PINS" not in r
    for arm in ("T6_s0", "T7_s0", "T8_s0", "T9_s0", "L2B_s0", "BHD_s0", "BHD_s1"):
        assert "C-BSM-PINS" not in ck.required_checks(arm, "B")
    assert "BSM" in ck.L3_KINDS and ck.L3_STEPS["BSM"] == 3000


def test_t6_t7_t8_t9_l2b_bhd_behaviour_unchanged(ck, ck9, ckl, ckh, l3chk):
    for arm in ("D3K_s0", "D3K_s1", "D9K_s0", "D9K_s1", "T6_s0", "T6_s1", "T7_s0", "T7_s1", "T8_s0", "T8_s1", "T9_s0", "T9_s1", "L2B_s0", "L2B_s1"):
        assert ck.required_checks(arm, "B") == ckl.required_checks(arm, "B"), arm
    for arm in ("BHD_s0", "BHD_s1"):
        assert ck.required_checks(arm, "B") == ckh.required_checks(arm, "B"), arm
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
    # the BHD kind (kit11) reads the same problems under the BSM checker as under its own: green and a mutant, on kit11's own trial argv and a BHD-shaped selfcheck
    bt = json.load(open(f"{KIT11}/records/arms/argv_BHD_s0.json"))["argv"]
    bsc = good_sc()
    bsc["levers"].pop("along_sup")
    c5 = good_c5(arm="BHD_s0")
    c5.update(schema="bhd-c5-v1")
    for toks, scx in ((bt, bsc), (setf(bt, "--dagger-p", "0.3"), bsc), (bt, None)):
        a = ck.bhd_pins_problems(toks, argv_of("T9_s0"), TREE_L2B, scx, "BHD_s0", c5, SC_SHA)
        b = ckh.bhd_pins_problems(toks, argv_of("T9_s0"), TREE_L2B, scx, "BHD_s0", c5, SC_SHA)
        assert a == b, (a, b)
    assert ck.bhd_pins_problems(bt, argv_of("T9_s0"), TREE_L2B, bsc, "BHD_s0", c5, SC_SHA) == []
    assert ck.BHD_BASE_GROUPS == ckh.BHD_BASE_GROUPS and ck.BHD_N_TRAINABLE == ckh.BHD_N_TRAINABLE


def test_c_argv_green_and_mutants(ck, l3chk, world):
    base, tmpl = l3chk.mapped_base(L3), l3chk.mapped_u_template(0, L3)
    w = world
    assert ck.rh_argv_problems(base, tmpl, w["toks"], "BSM_s0", "causal_g1x") == []
    t = w["toks"]
    muts = {
        "t9_argv_under_bsm_name": w["pair"], "bhd_argv_under_bsm_name": drop(drop(t, "--w-along-sup"), "--along-sup-windows"), "head_off": setf(t, "--along-head", "off"), "head_missing": drop(t, "--along-head"),
        "head_value_other": setf(t, "--along-head", "true"), "w_missing": drop(t, "--w-along-sup"), "windows_missing": drop(t, "--along-sup-windows"), "w_zero": setf(t, "--w-along-sup", "0.0"),
        "w_other": setf(t, "--w-along-sup", "0.5"), "w_is_bs4": setf(t, "--w-along-sup", "4.0"), "code_missing": drop(t, "--along-sup-code"), "code_any": setf(t, "--along-sup-code", "any"), "code_case": setf(t, "--along-sup-code", "Own"), "code_twice": t + ["--along-sup-code", "own"], "windows_flipped": setf(t, "--along-sup-windows", "all"), "windows_bad": setf(t, "--along-sup-windows", "none"), "w_twice": t + ["--w-along-sup", "1.0"],
        "dose_0.1": setf(t, "--dagger-p", "0.1"), "dose_0.3": setf(t, "--dagger-p", "0.3"), "label_missing": drop(t, "--dagger-label"), "label_human": setf(t, "--dagger-label", "human"),
        "cache_added": t + ["--dagger-label-cache", "x.npz"], "mode_added": t + ["--dagger-mode", "add"], "second_changed_flag": setf(t, "--lr", "2e-4"), "steps": setf(t, "--steps", "9000"),
        "lever3_bank": setf(t, "--dagger-bank", f"{L3}/bank/s0"), "out_is_t9": setf(t, "--out", f"{L3}/runs/T9_s0/train"), "extra_flag": t + ["--w-field", "2.0"],
    }
    for k, m in muts.items():
        assert ck.rh_argv_problems(base, tmpl, m, "BSM_s0", "causal_g1x"), f"mutant {k} was not refused by C-ARGV"


def test_c_rh_pair_green_and_mutants(ck, world):
    w = world
    assert ck.l3_pair_problems(w["toks"], w["pair"], "BSM_s0", "causal_g1x") == []
    muts = {"pair_is_itself": w["toks"], "second_flag_differs": setf(w["pair"], "--lr", "2e-4"), "pair_is_d3k": argv_of("D3K_s0"), "pair_is_t6": argv_of("T6_s0"), "pair_is_t7": argv_of("T7_s0"),
            "pair_is_t8": argv_of("T8_s0"), "pair_other_seed": argv_of("T9_s1"), "pair_dose_edited": setf(w["pair"], "--dagger-p", "0.3"), "pair_label_edited": setf(w["pair"], "--dagger-label", "human"),
            "pair_has_head": w["pair"] + ["--along-head", "on"], "pair_is_bhd": w["pair"] + ["--along-head", "on"], "pair_has_w": w["pair"] + ["--w-along-sup", "1.0"],
            "pair_has_windows": w["pair"] + ["--along-sup-windows", "swap"], "pair_has_code": w["pair"] + ["--along-sup-code", "own"], "pair_is_bs": argv_of("BS_s0")}
    for k, m in muts.items():
        assert ck.l3_pair_problems(w["toks"], m, "BSM_s0", "causal_g1x"), f"pair mutant {k} was not refused"
    assert ck.l3_pair_problems(w["toks"] + ["--dagger-label-cache", "x.npz"], w["pair"], "BSM_s0", "causal_g1x")
    assert ck.l3_pair_problems(setf(w["toks"], "--seed", "9"), w["pair"], "BSM_s0", "causal_g1x")
    for f in ("--along-head", "--w-along-sup", "--along-sup-windows", "--along-sup-code"):
        assert ck.l3_pair_problems(drop(w["toks"], f), w["pair"], "BSM_s0", "causal_g1x"), f"an arm without {f} was not refused by the pair"
    assert ck.bsm_pair_problems(w["toks"], argv_of("T6_s0"), "BSM_s0", "causal_g1x"), "T6 as the BSM pair was not refused by the BSM pair rule"


# ------------------------------------------------------------------------------------------------ C-BSM-PINS
def test_pins_green(world):
    assert pins(world) == []


def test_pins_mutants_argv_bank(world):
    w = world
    assert pins(w) == []
    t = w["toks"]
    assert pins(w, toks=w["pair"]), "T9's argv under the BSM name was not refused"
    assert pins(w, toks=setf(t, "--along-head", "off")) and pins(w, toks=drop(t, "--along-head")) and pins(w, toks=setf(t, "--along-head", "yes"))
    assert pins(w, toks=drop(t, "--w-along-sup")) and pins(w, toks=drop(t, "--along-sup-windows")), "a flag at its default (absent) was not refused"
    assert pins(w, toks=drop(t, "--along-sup-code")), "B-s's argv under the BSM name (the mask at its default) was not refused"
    for cv in ("any", "Own", "label", "", "own own"):
        assert pins(w, toks=setf(t, "--along-sup-code", cv)), cv
    for wv in ("0.0", "-1.0", "nan", "0.5", "4", "4.0", "2.0"):                  # 4.0 = BS4's weight under the BSM name; 1.0 is the arm's own
        assert pins(w, toks=setf(t, "--w-along-sup", wv)), wv
    for kv in ("all", "none", ""):
        assert pins(w, toks=setf(t, "--along-sup-windows", kv)), kv
    for dup in (t + ["--w-along-sup", "1.0"], t + ["--along-sup-windows", "swap"], t + ["--along-sup-code", "own"]):
        try:
            assert pins(w, toks=dup), "a repeated flag was not refused"
        except ValueError as e:                                              # the checker's own argv parser refuses a flag that appears twice
            assert "appears twice" in str(e)
    assert pins(w, toks=w["pair"] + ["--along-head", "on"]), "B-hd's argv under the BSM name was not refused"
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
    rels = list(ck.BSM_TREE_PINS) + list(ck.L2B_TREE_PREFIX_PINS)
    assert set(ck.BSM_TREE_PINS) == {"stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup_code.py", "stack/tests/test_v8f_along_sup.py", "stack/tanitad/models/v8f_mini.py", "stack/tests/test_v8f_along_head.py"}

    def make(name, mutate=None):
        root = tmp_path / name
        for rel in rels:
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f"{TREE_BSM}/{rel}", dst)
        if mutate:
            fp = root / mutate
            fp.write_bytes(fp.read_bytes() + b"\n# edit\n")
        return str(root).replace("\\", "/")
    w = world
    ok = make("tree_bsm")
    assert pins(w, root=ok) == []
    assert pins(w, root=make("tree_other")), "a tree under another name was not refused"
    assert pins(w, root=TREE_L2B), "tree_l2b as the root (the B-hd / L2B trainer under the BSM name) was not refused"
    assert pins(w, root=TREE_BS), "tree_bs as the root (B-s's trainer, no mask, under the BSM name) was not refused"
    assert pins(w, root=TREE_RECOV_F), "tree_recov(_f) under the BSM name was not refused"
    for i, rel in enumerate(rels):
        assert pins(w, root=make(f"mut{i}/tree_bsm", mutate=rel)), f"{rel} edited was not refused"


def test_pins_ticks_pin(ck, world, tmp_path):
    assert ck.t6_ticks_problems("C:/Users/Admin/deepbank/bank/s0", "BSM") == []
    d = tmp_path / "b"
    d.mkdir()
    b = json.load(open("C:/Users/Admin/deepbank/bank/s0/bank.json"))
    b["common"]["ticks"] = [1, 2]
    json.dump(b, open(d / "bank.json", "w"))
    assert ck.t6_ticks_problems(str(d), "BSM")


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
        "along_sup_missing": lambda s: s["levers"].pop("along_sup"), "along_sup_w_zero": lambda s: s["levers"]["along_sup"].update(w_along_sup=0.0),
        "along_sup_w_half": lambda s: s["levers"]["along_sup"].update(w_along_sup=0.5), "along_sup_windows_flipped": lambda s: s["levers"]["along_sup"].update(along_sup_windows="all"),
        "code_lever_missing": lambda s: s["levers"]["along_sup"].pop("along_sup_code"), "code_lever_any": lambda s: s["levers"]["along_sup"].update(along_sup_code="any"), "code_probe_missing": lambda s: s.pop("along_sup_code_probe"),
        "code_probe_no_own_rows": lambda s: s["along_sup_code_probe"].update(n_own_rows=0), "code_probe_no_label_rows": lambda s: s["along_sup_code_probe"].update(n_label_rows=0),
        "code_probe_term_diff_over_tol": lambda s: s["along_sup_code_probe"].update(max_abs_term_diff=1e-5), "code_probe_tol_loose": lambda s: s["along_sup_code_probe"].update(tol=1e-3), "code_probe_n_labelled_zero": lambda s: s["along_sup_code_probe"].update(n_labelled=0),
        "along_sup_extra_key": lambda s: s["levers"]["along_sup"].update(x=1), "along_sup_w_missing_key": lambda s: s["levers"]["along_sup"].pop("w_along_sup"), "along_sup_w_bool": lambda s: s["levers"]["along_sup"].update(w_along_sup=True),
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
        assert lev["params"] == ck.BSM_BASE_GROUPS and lev["n_params_trainable"] == ck.BSM_BASE_N_TRAINABLE == 7_214_495
        rec = json.load(open(f"{KIT9}/records/arms/T9_s{s}/selfcheck.json"))["levers"]
        assert rec["params"] == ck.BSM_BASE_GROUPS and rec["n_params_trainable"] == 7_214_495
    assert ck.BSM_N_TRAINABLE == 7_477_152 and ck.L2B_ALONG_PARAMS == 262_657


def test_c5_record_required_and_recomputed(world):
    w = world
    assert pins(w) == []
    assert pins(w, c5=None), "no C5 record was not refused"
    cases = {
        "schema": lambda c: c.update(schema="t9-c5-v1"), "arm": lambda c: c.update(arm="BSM_s1"), "label": lambda c: c.update(label="human"),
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


def test_asup_record_required_and_recomputed(world):
    w = world
    assert pins(w) == []
    assert pins(w, asup=None), "no along_sup probe record was not refused"
    cases = {
        "schema": lambda a: a.update(schema="bsm-c5-v1"), "arm": lambda a: a.update(arm="BSM_s1"), "bound_to_another_selfcheck": lambda a: a.update(selfcheck_sha256="ee" * 32), "mode_synthetic": lambda a: a.update(mode="synthetic"),
        "w_other": lambda a: a.update(w=0.5), "windows_other": lambda a: a.update(windows="all"), "no_probe": lambda a: a.pop("probe"), "no_label_check": lambda a: a.pop("label_check"),
        "n_swapped_zero": lambda a: a["probe"].update(n_swapped=0), "n_ok_not_swapped": lambda a: a["probe"].update(n_ok_rows=64), "term_zero": lambda a: a["probe"].update(term=0.0),
        "term_nan": lambda a: a["probe"].update(term=float("nan")), "term_missing": lambda a: a["probe"].pop("term"), "term_not_logged": lambda a: a["probe"].update(term_logged=False),
        "dv_tgt_all_zero": lambda a: a["probe"].update(n_swapped_dv_tgt_nonzero=0), "total_not_w_times_term": lambda a: a["probe"].update(total_minus_total_without=0.0),
        "head_grad_zero": lambda a: a["probe"].update(head_grad_term_only=0.0), "head_grad_missing": lambda a: a["probe"].pop("head_grad_term_only"), "a_head_param_unreached": lambda a: a["probe"].update(n_head_params_zero_grad=1),
        "control_prior_1e-9": lambda a: a["probe"].update(control_prior_grad=1e-9), "control_o2_1e-9": lambda a: a["probe"].update(control_head_o2_grad=1e-9), "control_missing": lambda a: a["probe"].pop("control_head_o2_grad"),
        "zero_mask_term_1e-9": lambda a: a["probe"].update(zero_mask_term=1e-9), "zero_mask_grad_1e-9": lambda a: a["probe"].update(zero_mask_head_grad=1e-9),
        "label_n_zero": lambda a: a["label_check"].update(n=0), "label_diff_1e-3": lambda a: a["label_check"].update(max_abs_diff=1e-3), "label_diff_just_over": lambda a: a["label_check"].update(max_abs_diff=1.1e-5),
        "label_diff_nan": lambda a: a["label_check"].update(max_abs_diff=float("nan")), "label_diff_missing": lambda a: a["label_check"].pop("max_abs_diff"),
        "label_mean_missing": lambda a: a["label_check"].pop("mean_dv_tgt"), "label_median_nan": lambda a: a["label_check"].update(median_abs_dv_tgt=float("nan")),
        "label_source_wrong": lambda a: a["label_check"].update(source="the batch itself"),
    }
    for k, f in cases.items():
        a = good_asup()
        f(a)
        assert pins(w, asup=a), f"asup mutant {k} was not refused"
    a = good_asup()
    a["pass"] = True
    a["probe"]["term"] = 0.0
    assert pins(w, asup=a), "a record whose own pass is true but whose numbers read bad was not refused"
    a = good_asup()
    a["label_check"]["max_abs_diff"] = 1e-5
    assert pins(w, asup=a) == [], "the bar is <= 1e-5 (inclusive)"


def test_g_dvb_reads_the_built_levers_not_the_argv_alone(world):
    w = world
    for key, val in (("w_along_sup", 0.5), ("w_along_sup", 0.0), ("along_sup_windows", "all"), ("along_sup_code", "any")):
        sc = good_sc()
        sc["levers"]["along_sup"][key] = val
        r = pins(w, sc=sc)
        assert r and any("G-DVB" in x for x in r), (key, val, r)
    sc = good_sc()
    sc["levers"].pop("along_sup")
    assert any("G-DVB" in x for x in pins(w, sc=sc)), "no built lever to compare the argv with was not a G-DVB failure"
    assert pins(w, sc=good_sc(), toks=setf(w["toks"], "--w-along-sup", "0.5")), "an argv value that differs from the built one was not refused"
    sc = good_sc()
    sc["levers"]["along_sup"].pop("along_sup_code")
    assert any("G-DVB" in x for x in pins(w, sc=sc)), "a built run that reports no along_sup_code was not a G-DVB failure"


def test_g_hyg_params_equal_bhds_and_the_loss_adds_none(ck, ckh):
    assert ck.BSM_BASE_GROUPS == ckh.BHD_BASE_GROUPS and ck.BSM_N_TRAINABLE == ckh.BHD_N_TRAINABLE == 7_477_152
    assert ck.bsm_hyg_problems(good_sc()) == []
    src = open(TREE_BSM + "/stack/scripts/v8f_mini_train.py", encoding="utf-8").read()
    i, j = src.index("class AlongSup:"), src.index("def make_along_sup(a):")
    assert "nn.Parameter" not in src[i:j] and "torch.nn.Linear" not in src[i:j] and "register_parameter" not in src[i:j], "the stage defines a parameter"


def test_share_rule_pure(ck):
    assert ck.bsm_share_problems({"dagger_label_replaced": 74878, "dagger_rows": 191664}) == []
    assert ck.bsm_share_problems({"dagger_label_replaced": 10, "dagger_rows": 191664})
    assert ck.bsm_share_problems({"dagger_label_replaced": 0, "dagger_rows": 100}) and ck.bsm_share_problems({}) and ck.bsm_share_problems(None)


def test_token_requires_the_bsm_pins(ck):
    src = open(CHECKER_PATH, encoding="utf-8").read()
    assert 'put("C-BSM-PINS"' in src and "REQUIRED_BS" in src and "if kind == \"BSM\":" in src
    assert src.count("bsm_pins_problems(") >= 2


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
    return {"done": True, "steps": 3000, "along_head": "on", "dagger_label_replaced": 74878, "dagger_n": 76885, "dagger_rows": 191664, "levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}},
            "selfcheck": {"info": {"dagger": {"speed_label": {"label": "speed_v1", "n_eligible": 100, "n_eligible_after": 100}}}}}


def _write_log(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


_GOOD_LOG = [{"step": 50 * (i + 1), "along_sup": 1.4 - 0.001 * i, "along_sup_n": 20, "along_sup_tf": 4 + (i % 3)} for i in range(60)]          # PREREG_L2_BSM C3: 60 lines, along_sup_tf > 0 on >= 50


def test_run_record_check(AR, tmp_path):
    root = str(tmp_path).replace("\\", "/")
    d = f"{root}/runs/BSM_s0/train"
    os.makedirs(d)
    json.dump({"argv": LA.render("BSM_s0")}, open(f"{root}/runs/BSM_s0/argv.json", "w"))
    _write_log(f"{d}/train_log.jsonl", _GOOD_LOG)
    names = ["a.weight", "along_head.0.weight", "along_head.2.weight"]
    ckd = {"model": {"along_head.2.weight": _T(True)}, "opt": {"state": {0: {}, 1: {}, 2: {}}, "param_groups": [{"params": [0, 1, 2]}]}, "names": names}
    open(f"{d}/ckpt_last.pt", "wb").write(b"x")
    good = _good_summary()
    json.dump(good, open(f"{d}/summary.json", "w"))
    assert AR.run_record_problems("BSM_s0", root, ck_loader=lambda p: ckd) == []
    for k, v in (("levers", {}), ("levers", {"along_sup": {"w_along_sup": 0.0, "along_sup_windows": "swap"}}), ("levers", {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "all", "along_sup_code": "own"}}), ("levers", {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap"}}),
                 ("levers", {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "any"}}), ("levers", {"along_sup": {"w_along_sup": 4.0, "along_sup_windows": "swap", "along_sup_code": "own"}})):
        json.dump({**good, k: v}, open(f"{d}/summary.json", "w"))
        assert AR.run_record_problems("BSM_s0", root, ck_loader=lambda p: ckd), f"run record with levers {v!r} was not a FAIL"
    for nm, rows in (("no_term_on_any_line", [{"step": 50}, {"step": 100}]), ("n_zero_everywhere", [{"step": 50, "along_sup": 1.4, "along_sup_n": 0}]), ("tf_zero_everywhere", [{**r, "along_sup_tf": 0} for r in _GOOD_LOG]), ("tf_key_absent", [{k: v for k, v in r.items() if k != "along_sup_tf"} for r in _GOOD_LOG]),
                     ("tf_positive_on_49_of_60", [{**r, "along_sup_tf": (0 if i < 11 else 3) if i != 59 else 0} for i, r in enumerate(_GOOD_LOG)]), ("fifty_nine_lines", _GOOD_LOG[:59]), ("sixty_one_lines", _GOOD_LOG + [{**_GOOD_LOG[-1], "step": 3050}]),
                     ("tf_negative", [{**r, "along_sup_tf": -1} for r in _GOOD_LOG]), ("tf_nan", [{**r, "along_sup_tf": float("nan")} for r in _GOOD_LOG]), ("nan_term", _GOOD_LOG + [{"step": 150, "along_sup": float("nan"), "along_sup_n": 3}]),
                     ("negative_term", [{"step": 50, "along_sup": -0.1, "along_sup_n": 3}]), ("empty_log", [])):
        _write_log(f"{d}/train_log.jsonl", rows)
        json.dump(good, open(f"{d}/summary.json", "w"))
        assert AR.run_record_problems("BSM_s0", root, ck_loader=lambda p: ckd), f"run record with the log case {nm} was not a FAIL"
    _write_log(f"{d}/train_log.jsonl", _GOOD_LOG)
    os.rename(f"{d}/train_log.jsonl", f"{d}/x.jsonl")
    json.dump(good, open(f"{d}/summary.json", "w"))
    assert AR.run_record_problems("BSM_s0", root, ck_loader=lambda p: ckd), "no training log was not a FAIL"
    os.rename(f"{d}/x.jsonl", f"{d}/train_log.jsonl")
    json.dump(good, open(f"{d}/summary.json", "w"))
    for k, v in (("done", False), ("steps", 2999), ("along_head", "off"), ("along_head", None), ("dagger_label_replaced", 0), ("dagger_n", 0), ("dagger_label_replaced", 1000), ("dagger_rows", 0)):
        m = {**good, k: v}
        json.dump(m, open(f"{d}/summary.json", "w"))
        assert AR.run_record_problems("BSM_s0", root, ck_loader=lambda p: ckd), f"run record with {k}={v!r} was not a FAIL"
    for sl in ({"label": "human", "n_eligible": 100, "n_eligible_after": 100}, {"label": "speed_v1", "n_eligible": 100, "n_eligible_after": 99},
               {"label": "speed_v1", "n_eligible": 100, "n_eligible_after": 100, "label_cache": {}}, {}):
        m = {**good, "selfcheck": {"info": {"dagger": {"speed_label": sl}}}}
        json.dump(m, open(f"{d}/summary.json", "w"))
        assert AR.run_record_problems("BSM_s0", root, ck_loader=lambda p: ckd), f"run record with label block {sl} was not a FAIL"
    json.dump(good, open(f"{d}/summary.json", "w"))
    bad = {**ckd, "model": {"along_head.2.weight": _T(False)}}
    assert AR.run_record_problems("BSM_s0", root, ck_loader=lambda p: bad), "a zero last weight was not a FAIL"
    bad = {**ckd, "opt": {"state": {0: {}, 1: {}}, "param_groups": [{"params": [0, 1, 2]}]}}
    assert AR.run_record_problems("BSM_s0", root, ck_loader=lambda p: bad), "a head parameter without optimiser state was not a FAIL"
    bad = {**ckd, "strict_problems": ["unexpected key"]}
    assert AR.run_record_problems("BSM_s0", root, ck_loader=lambda p: bad), "a strict-load failure was not a FAIL"
    os.remove(f"{d}/ckpt_last.pt")
    assert AR.run_record_problems("BSM_s0", root, ck_loader=lambda p: ckd), "no checkpoint was not a FAIL"
    os.remove(f"{d}/summary.json")
    assert AR.run_record_problems("BSM_s0", root)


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


# ------------------------------------------------------------------------------------------------ records (kit14's, in place), evidence, tree, go record, chain
def test_records_gate(tmp_path):
    RG = _load("bsm_records_gate_t", RG_PATH)
    d = str(tmp_path)
    msha = "bf35fe0f" + "0" * 56
    assert RG.problems(d, msha=msha, tree_ok=None, go_checks=False)                                 # nothing there: refused
    good = {"gsuite_bsm.json": {"pass": True, "new_tree_manifest_sha256": msha, "n_regressions": 0, "new_test_failures": [], "missing_in_new": [], "regression_arm": {"reads_as_regression": True},
                               "written_by": "bsm_suite.py compare", "new_along_sup_code_tests": {"n": 12, "n_pass": 12}, "old_along_sup_tests": {"n": 11, "n_pass": 11}},
            "geval_bsm.json": {"pass": True, "tree_manifest_sha256": msha}, "gckpt_bsm.json": {"pass": True, "tree_manifest_sha256": msha}}
    for k, v in good.items():
        json.dump(v, open(f"{d}/{k}", "w"))
    assert RG.problems(d, msha=msha, tree_ok=None, go_checks=False) == []
    assert RG.problems(d, msha="b9ea2046" + msha[8:], tree_ok=None, go_checks=False), "tree_bs's manifest b9ea2046... (the B-s records) was not refused"
    for k in good:
        for edit in ({"pass": False}, {("new_" if k.startswith("gs") else "") + "tree_manifest_sha256": "x" * 64}):
            json.dump({**good[k], **edit}, open(f"{d}/{k}", "w"))
            assert RG.problems(d, msha=msha, tree_ok=None, go_checks=False), (k, edit)
        json.dump(good[k], open(f"{d}/{k}", "w"))
    for edit in ({"n_regressions": 1}, {"new_test_failures": ["x"]}, {"missing_in_new": ["x"]}, {"regression_arm": {"reads_as_regression": False}}, {"written_by": "hand"}, {"new_along_sup_code_tests": {"n": 12, "n_pass": 11}}, {"new_along_sup_code_tests": {"n": 11, "n_pass": 11}}, {"old_along_sup_tests": {"n": 11, "n_pass": 10}}):
        json.dump({**good["gsuite_bsm.json"], **edit}, open(f"{d}/gsuite_bsm.json", "w"))
        assert RG.problems(d, msha=msha, tree_ok=None, go_checks=False), edit
    json.dump(good["gsuite_bsm.json"], open(f"{d}/gsuite_bsm.json", "w"))
    os.remove(f"{d}/gckpt_bsm.json")
    assert RG.problems(d, msha=msha, tree_ok=None, go_checks=False)


def test_records_gate_prereg_and_go_record(tmp_path):
    RG = _load("bsm_records_gate_t", RG_PATH)
    md, shaf, go = tmp_path / "PREREG_L2_BSM.md", tmp_path / "PREREG_L2_BSM.sha256", tmp_path / "go.json"
    ad = tmp_path / "arms"
    ad.mkdir()
    for arm in LA.ARMS:
        json.dump({"argv": LA.render(arm)}, open(ad / f"argv_{arm}.json", "w"))
    assert RG.prereg_problems(str(md), str(shaf)), "no prereg was not refused"
    md.write_bytes(b"the frozen prereg\n")
    assert RG.prereg_problems(str(md), str(shaf)), "no sha256 file was not refused"
    h = hashlib.sha256(md.read_bytes()).hexdigest()
    shaf.write_text(f"{h}  PREREG_L2_BSM.md\n")
    assert RG.prereg_problems(str(md), str(shaf)) == []
    shaf.write_text(f"{'0' * 64}  PREREG_L2_BSM.md\n")
    assert RG.prereg_problems(str(md), str(shaf)), "a sha256 that is not the prereg's was not refused"
    shaf.write_text("not a hash\n")
    assert RG.prereg_problems(str(md), str(shaf))
    md.write_bytes(b"the frozen prereg, edited\n")
    shaf.write_text(f"{h}\n")
    assert RG.prereg_problems(str(md), str(shaf)), "an edited prereg was not refused"
    goodgo = {"go": "Yes, build and run", "date_utc": "2026-12-19", "card": "next_recov/PI_CARD_CODE_AFTER.md", "option": 1, "asked": "x", "prereg": "next_recov/l2/PREREG_L2_BSM.md",
              "prereg_sha256": hashlib.sha256(open(RG.PREREG_MD, "rb").read()).hexdigest(), "arms": ["BSM_s0", "BSM_s1"], "w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own", "scope": "x"}
    assert RG.go_argv_problems(str(go), str(ad)), "no go record was not refused"
    json.dump(goodgo, open(go, "w"))
    assert RG.go_argv_problems(str(go), str(ad)) == []
    for k, m in {"arms_one": {"arms": ["BSM_s0"]}, "arms_other": {"arms": ["BSM_s0", "BHD_s1"]}, "w_other": {"w_along_sup": 0.5}, "w_none": {"w_along_sup": None}, "w_bool": {"w_along_sup": True},
                 "windows_other": {"along_sup_windows": "all"}, "windows_missing": {"along_sup_windows": None}, "code_any": {"along_sup_code": "any"}, "code_missing": {"along_sup_code": None}, "prereg_sha_other": {"prereg_sha256": "0" * 64}}.items():
        json.dump({**goodgo, **m}, open(go, "w"))
        assert RG.go_argv_problems(str(go), str(ad)), f"go record mutant {k} was accepted"
    json.dump(goodgo, open(go, "w"))
    t1 = LA.render("BSM_s1")
    json.dump({"argv": setf(t1, "--along-sup-windows", "all")}, open(ad / "argv_BSM_s1.json", "w"))
    assert RG.go_argv_problems(str(go), str(ad)), "one arm's argv differing from the go record was not refused"
    json.dump({"argv": drop(t1, "--along-sup-code")}, open(ad / "argv_BSM_s1.json", "w"))
    assert RG.go_argv_problems(str(go), str(ad)), "an arm's argv without --along-sup-code was not refused"
    json.dump({"argv": setf(t1, "--along-sup-code", "any")}, open(ad / "argv_BSM_s1.json", "w"))
    assert RG.go_argv_problems(str(go), str(ad)), "an arm's argv with --along-sup-code any was not refused"


def test_records_gate_reads_kit14_records_in_place_and_refuses_without_the_go():
    RG = _load("bsm_records_gate_t", RG_PATH)
    assert RG.REC == KIT14 + "/records" and RG.TREE == TREE_BSM
    r = json.load(open(f"{KIT14}/records/TREE_OK_BSM.json"))
    have = all(os.path.isfile(f"{RG.REC}/{fn}") for fn in RG.FILES.values())
    bad_rec = RG.problems(msha=r["manifest_sha256"], tree_ok=None, go_checks=False)
    if have:
        assert bad_rec == [], "kit14's records do not name the tree_bsm manifest"
    else:
        assert any("no record" in x for x in bad_rec), "records still to be produced (G-SUITE / G-EVAL / G-CKPT): the gate must refuse"      # PENDING until the checks driver has written them
    bad = RG.problems(msha=r["manifest_sha256"], tree_ok=None)
    if not os.path.isfile(RG.PREREG_MD):
        assert any("prereg" in x for x in bad), "no prereg on disk: the gate must refuse"
    if not os.path.isfile(RG.GO_PATH):
        assert any("PI-go record" in x for x in bad), "no go record on disk: the gate must refuse"


def _ev_cmd(out, recs=None):
    ue = f"{L3KIT}/inputs/records/dscale10k/gate/evidence_UE_s0.json"
    cmd = [PY, "-I", KIT14 + "/bsm_evidence.py", "--arm", "BSM_s0", "--tree", TREE_BSM, "--ue-evidence", ue, "--out", str(out)]
    return cmd + (["--records", str(recs)] if recs else [])


def test_evidence_refuses_missing_and_other_manifest(tmp_path):
    recs = tmp_path / "recs"
    recs.mkdir()
    out2 = tmp_path / "ev2.json"
    r = subprocess.run(_ev_cmd(out2, recs), capture_output=True, text=True)
    assert r.returncode == 1 and "no G-EVAL record" in r.stdout and not out2.exists()
    for n in ("geval_bsm", "gckpt_bsm", "gsuite_bsm"):
        json.dump({"pass": True, "tree_manifest_sha256": "0" * 64, "new_tree_manifest_sha256": "0" * 64, "n_regressions": 0}, open(recs / f"{n}.json", "w"))
    r = subprocess.run(_ev_cmd(out2, recs), capture_output=True, text=True)
    assert r.returncode == 1 and "names tree manifest" in r.stdout and not out2.exists()


def test_tree_record_ok():
    r = json.load(open(KIT14 + "/records/TREE_OK_BSM.json"))
    assert r["ok"] is True and r["differing_files"] == r["expected_files"] and r["manifest_sha256"].startswith("bf35fe0f") and r["src_manifest_sha256"].startswith("b9ea2046")
    assert r["src"].endswith("/tree_bs") and r["dst"].endswith("/tree_bsm") and r["only_in_dst"] == ["stack/tests/test_v8f_along_sup_code.py"] and r["only_in_src"] == []
    assert r["code_file_sha256"]["stack/scripts/v8f_mini_train.py"].startswith("bc3376ac") and r["code_file_sha256"]["stack/tests/test_v8f_along_sup_code.py"].startswith("0e92a13f") and r["src_trainer_sha256"].startswith("53c953b9")


def test_bsm_tree_main_refuses_an_extra_changed_file(tmp_path):
    """the identity check on two tiny stand-in trees: an extra differing file, a missing file, or the wrong trainer all read FAIL (control: the real pair reads OK)"""
    BT = _load("bsm_tree_t", TREE_PATH)
    for name in ("a", "b"):
        for rel in ("stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup_code.py", "stack/x.py", "taniteval/y.py"):
            fp = tmp_path / name / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(f"{name}-{rel}")
    w = BT.walk(str(tmp_path / "a"))
    assert set(w) == {"stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup_code.py", "stack/x.py", "taniteval/y.py"}
    assert BT.main(str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "o.json")) == 1, "stand-in trees with other shas must not read OK"
    assert json.load(open(tmp_path / "o.json"))["ok"] is False
    r = json.load(open(KIT14 + "/records/TREE_OK_BSM.json"))
    assert r["ok"] is True


def test_go_record_validation(tmp_path):
    CH = _load("run_bsm_chain_t", CHAIN_PATH)
    prereg = CH.PREREG_MD
    good = {"go": "Yes, build and run", "date_utc": "2026-12-19", "card": "next_recov/PI_CARD_CODE_AFTER.md", "option": 1, "asked": "Should I build and run the supervision-mask training arm?",
            "prereg": "next_recov/l2/PREREG_L2_BSM.md", "prereg_sha256": hashlib.sha256(open(prereg, "rb").read()).hexdigest(), "arms": ["BSM_s0", "BSM_s1"], "w_along_sup": 1.0,
            "along_sup_windows": "swap", "along_sup_code": "own", "scope": "build the mechanism and launch kit, then train the two arms on the dev box GPU and run the CPU read; nothing else"}
    p = str(tmp_path / "go.json")
    json.dump(good, open(p, "w"))
    assert CH.go_problems(p) == []
    assert CH.go_problems(str(tmp_path / "absent.json"))
    open(p, "w").write("not json")
    assert CH.go_problems(p)
    muts = {"arms_one": {"arms": ["BSM_s0"]}, "arms_other": {"arms": ["BSM_s0", "T9_s1"]}, "arms_reversed": {"arms": ["BSM_s1", "BSM_s0"]}, "arms_bs4": {"arms": ["BS4_s0", "BS4_s1"]}, "bad_date": {"date_utc": "yesterday"},
            "future": {"date_utc": "2099-01-01"}, "empty_scope": {"scope": " "}, "extra_key": {"x": 1}, "w_zero": {"w_along_sup": 0.0}, "w_negative": {"w_along_sup": -1.0}, "w_nan": {"w_along_sup": float("nan")},
            "w_four": {"w_along_sup": 4.0}, "w_string": {"w_along_sup": "1.0"}, "w_bool": {"w_along_sup": True}, "windows_all": {"along_sup_windows": "all"}, "windows_none": {"along_sup_windows": "none"}, "windows_missing": {"along_sup_windows": None},
            "code_any": {"along_sup_code": "any"}, "code_none": {"along_sup_code": None}, "code_case": {"along_sup_code": "Own"}, "prereg_path": {"prereg": "next_recov/l2/PREREG_L2_BS4.md"},
            "prereg_sha_other": {"prereg_sha256": "0" * 64}, "prereg_sha_missing": {"prereg_sha256": None}, "go_empty": {"go": ""}, "option_none": {"option": None}, "card_empty": {"card": ""}}
    for k, m in muts.items():
        json.dump({**good, **m}, open(p, "w"))
        assert CH.go_problems(p), f"go-record mutant {k} was accepted"
    for key in ("scope", "w_along_sup", "along_sup_windows", "along_sup_code", "prereg_sha256", "arms", "go", "date_utc"):
        json.dump({k: v for k, v in good.items() if k != key}, open(p, "w"))
        assert CH.go_problems(p), f"a go record without {key} was accepted"
    json.dump(good, open(p, "w"))
    other = tmp_path / "other_prereg.md"
    other.write_text("an edited prereg\n", encoding="utf-8")
    assert CH.go_problems(p, prereg=str(other)), "a go record whose prereg_sha256 is not the prereg's was accepted"


def test_chain_plan_and_go_check_first():
    CH = _load("run_bsm_chain_t", CHAIN_PATH)
    names = CH.plan()
    assert names[0] == "tree_identity" and not any("cache" in n for n in names)
    assert [n for n in names if n.startswith("train_")] == ["train_BSM_s0", "train_BSM_s1"]
    assert names.index("records_gate") < names.index("smoke_BSM_s0") < names.index("dry_BSM_s0") < names.index("mint_BSM_s0") < names.index("train_BSM_s0")
    assert {"t7_gate_on_bsm_checker", "t8_gate_on_bsm_checker", "t9_gate_on_bsm_checker", "l2b_gate_on_bsm_checker", "bhd_gate_on_bsm_checker", "bsm_mutants"} <= set(names)
    src = open(CHAIN_PATH, encoding="utf-8").read()
    assert src.index("bad = go_problems()") < src.index("RG.prereg_problems()") < src.index("os.makedirs(DONE") < src.index('step("tree_identity"')
    assert CH.GO_PATH == "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/records/PI_GO_BSM.json" and CH.DONE == "C:/Users/Admin/deepbank/done_bsm" and CH.LOGS == "C:/Users/Admin/deepbank/bsm_logs"
    assert "15.0, polls=3" in src and src.count("polls=polls") == 1 and "def wait_commit(name, need, max_s=24 * 3600, polls=2):" in src, "the training steps start only with free commit >= 15 GiB on 3 polls"
    scan = [(f, os.path.join(KIT14, f)) for f in os.listdir(KIT14) if f.endswith(".py") and f not in ("test_bsm_gate.py", "test_bsm_chain_dry.py", "run_bsm_mutants.py", "test_bsm_asup_probe.py")]
    if EXTRA_KIT_FILE:
        scan.append((os.path.basename(EXTRA_KIT_FILE), EXTRA_KIT_FILE))
    for f, fp in scan:
        if True:
            t = open(fp, encoding="utf-8").read()
            import re
            assert not re.search(r"open\(\s*(GO_PATH|go|g)[^)]*['\"][wax]b?['\"]", t), f"{f} opens the go record for writing"
            assert 'PI_GO_BSM.json", "w"' not in t and "PI_GO_BSM.json', 'w'" not in t, f
            assert "PI_GO_BSM" not in t or f in ("run_bsm_chain.py", "patch_checker_bsm.py", "bsm_records_gate.py", "prelaunch_bsm.py"), f"{f} mentions the go record"      # prelaunch_bsm.py only READS it
            assert not (f == "bsm_records_gate.py" and ('"w")' in t or "'w')" in t or "write_text" in t)), "the records gate writes a file"
    assert not os.path.exists(KIT14 + "/records/PI_GO_BSM.json"), "a go record inside the kit: the MM's go record lives in next_recov/bsm/records only"


def test_patched_checker_reproduces_byte_for_byte(tmp_path):
    out = str(tmp_path / "patch").replace("\\", "/")
    os.makedirs(out, exist_ok=True)
    r = subprocess.run([PY, "-I", KIT14 + "/patch_checker_bsm.py", out + "/x.py"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert " replacements; sha256 " in r.stdout
    if CHECKER_PATH == KIT14 + "/dscale10k_check_bsm.py":
        assert open(out + "/x.py", "rb").read() == open(CHECKER_PATH, "rb").read()


# ------------------------------------------------------------------------------------------------ every entry script imports under `python -I` (the B-hd read crashed on a missing sibling import)
@pytest.mark.parametrize("script,args,rc_ok,needle", [
    ("bsm_argv.py", ["--help"], (0,), "usage"), ("bsm_chk.py", ["--help"], (0,), "usage"), ("bsm_evidence.py", ["--help"], (0,), "usage"), ("bsm_gpu_smoke.py", ["--help"], (0,), "usage"),
    ("bsm_sc.py", ["--help"], (0,), "bsm_sc.py"), ("bsm_suite.py", ["--help"], (0,), "usage"), ("bsm_arm_run.py", ["--help"], (2,), "unknown tag"),
    ("bsm_records.py", ["nope"], (1,), "KeyError"), ("bsm_records_gate.py", [], (0, 1), "ZZ BSM RECORDS GATE"), ("run_bsm_mutants.py", ["--check-anchors"], (0,), "anchors apply exactly once"),
])
def test_entry_script_runs_under_dash_I(script, args, rc_ok, needle, tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, "-I", f"{KIT14}/{script}"] + args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=str(tmp_path), timeout=600, stdin=subprocess.DEVNULL)
    out = r.stdout + r.stderr
    assert "ModuleNotFoundError" not in out and "ImportError" not in out, out[-600:]
    assert r.returncode in rc_ok and needle in out, (script, r.returncode, out[-400:])


# MM 2026-12-10: run_bsm_chain.py is checked under `python -I` through a wrapper, never run bare. Run bare, it refused only while no go
# record existed; once the MM wrote records/PI_GO_BSM.json it started the REAL chain (tree_identity, argv_render, argv_verify ran, then its
# own test_bsm_gate step, which ran this file again). The wrapper loads the real file under -I (its own sys.path insert must make the
# sibling bsm_records_gate importable), points GO_PATH at a missing file, moves DONE / LOGS into tmp and replaces step() by an exit 99,
# so even a chain whose go check is broken reaches no real step.
_DASH_I_WRAP = r'''import importlib.util, sys
p, tmp = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("rbc_dash_i", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
import bsm_records_gate
m.GO_PATH = tmp + "/no_go_record.json"
m.DONE, m.LOGS = tmp + "/done", tmp + "/logs"
def _no_step(*a, **k):
    print("STEP REACHED", a[:1], flush=True)
    sys.exit(99)
m.step = _no_step
sys.exit(m.main())
'''


def test_run_bsm_chain_under_dash_I_refuses_without_a_go_and_runs_no_step(tmp_path):
    w = tmp_path / "wrap_chain.py"
    w.write_text(_DASH_I_WRAP, encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, "-I", str(w), f"{KIT14}/run_bsm_chain.py", str(tmp_path).replace("\\", "/")], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, cwd=str(tmp_path), timeout=600, stdin=subprocess.DEVNULL)
    out = r.stdout + r.stderr
    assert "ModuleNotFoundError" not in out and "ImportError" not in out, out[-600:]
    assert r.returncode == 3 and "ZZ BSM CHAIN REFUSED ZZ" in out and "STEP REACHED" not in out, (r.returncode, out[-400:])
    assert not (tmp_path / "done").exists(), "a refused chain created its done folder"


def test_bsm_tree_dash_I_runs_on_the_real_pair(tmp_path):
    out = str(tmp_path / "t.json")
    r = subprocess.run([PY, "-I", TREE_PATH, TREE_BS, TREE_BSM, out], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900, stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and "ZZ BSM TREE OK" in r.stdout, r.stdout[-400:] + r.stderr[-400:]
    assert json.load(open(out))["manifest_sha256"] == json.load(open(KIT14 + "/records/TREE_OK_BSM.json"))["manifest_sha256"]


# ------------------------------------------------------------------------------------------------ MM 2026-12-10: the seven mutants the first full 101-mutant run left GREEN
# (N10, N22, N27, A16, R01, R02, R04; kit14/MUTANTS_RESULT_BSM.txt 94 of 101). Each test below asserts the SPECIFIC message its check
# emits, never only "something was refused": a neighbouring check covers the same failure, so a refusal alone did not tell a removed
# check from a present one. R01 / R02 / R04 no longer depend on whether the real prereg or go record exist (the older test asserted the
# refusal only while they were absent, so writing the go record at the PI's go silently disarmed it).
def test_mm_lever_windows_value_is_its_own_check():                                   # N10
    ck = _load("chk_mm_n10", CHECKER_PATH)
    k_other = "all" if ck.BSM_K == "swap" else "swap"
    sc = {"levers": {"along_sup": {"w_along_sup": float(ck.BSM_W), "along_sup_windows": k_other, "along_sup_code": "own"}}}
    bad = ck.bsm_along_sup_lever_problems(sc)
    assert any("levers.along_sup.along_sup_windows reads" in x for x in bad), bad
    assert ck.bsm_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": float(ck.BSM_W), "along_sup_windows": ck.BSM_K, "along_sup_code": "own"}}}) == []


def test_mm13_cleanup_guard_accepts_every_own_temp_path_and_nothing_else():
    import re
    src = open(os.path.dirname(os.path.abspath(CHECKER_PATH)).replace("\\", "/") + "/run_bsm_chain.py", encoding="utf-8").read() if os.path.isfile(os.path.dirname(os.path.abspath(CHECKER_PATH)) + "/run_bsm_chain.py") \
        else open("F:/TanitAD-scratch/rollhist/deepbank/kit14/run_bsm_chain.py", encoding="utf-8").read()
    pre = re.findall(r'assert p\.startswith\(R \+ "(/[a-z0-9_]+)"\), p', src)
    own = re.findall(r'R \+ "(/[a-z0-9_]+)"', re.search(r"^OWN_TEMP = \((.*?)\)", src, re.M | re.S).group(1))
    assert len(pre) == 1 and len(own) >= 7, (pre, own)
    assert all(o.startswith(pre[0]) for o in own), "the cleanup guard refuses the chain's own temp folders: " + repr((pre, own))
    assert not any(x.startswith(pre[0]) for x in ("/bs_test_bt", "/done_bsm", "/lever3")), pre


def test_mm13_lever_w_value_is_its_own_check():                                       # N09
    ck = _load("chk_mm13_n09", CHECKER_PATH)
    for w in (0.0, 0.5, 4.0, float(ck.BSM_W) + 1.0, float("nan"), True, None, str(ck.BSM_W)):
        bad = ck.bsm_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": w, "along_sup_windows": ck.BSM_K, "along_sup_code": "own"}}})
        assert any("levers.along_sup.w_along_sup reads" in x for x in bad), (w, bad)
    assert ck.bsm_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": float(ck.BSM_W), "along_sup_windows": ck.BSM_K, "along_sup_code": "own"}}}) == []


def test_mm_asup_zero_swapped_rows_is_its_own_check():                                # N22
    ck = _load("chk_mm_n22", CHECKER_PATH)
    rec = {"schema": ck.BSM_ASUP_SCHEMA, "arm": "BSM_s0", "selfcheck_sha256": "a" * 64, "mode": "real", "w": float(ck.BSM_W), "windows": ck.BSM_K,
           "probe": {"n_rows": 64, "n_swapped": 0, "n_ok_rows": 0, "term": 1.31, "term_logged": True}}
    bad = ck.bsm_asup_problems(rec, "BSM_s0", "a" * 64)
    assert any("n_swapped reads 0" in x for x in bad), bad


def test_mm_mint_hands_the_asup_record_it_read_to_the_pins_check():                   # N27
    src = open(CHECKER_PATH, encoding="utf-8").read()
    i = src.index('        if kind == "BSM":')
    blk = src[i:src.index('put("C-BSM-PINS"', i) + 400]
    assert '_as = json.load(open(_asp, encoding="utf-8")) if _asp and os.path.isfile(_asp) else None' in blk, "the mint does not read asup_bsm.json next to the selfcheck"
    assert "sha_file(a.selfcheck) if sc else None, _as)" in blk, "the mint does not hand the asup record it read to bsm_pins_problems"


def test_mm_arm_run_names_a_log_without_the_term(tmp_path):                           # A16
    ar = _load("arm_mm_a16", ARM_RUN_PATH)
    log = tmp_path / "train_log.jsonl"
    log.write_text("\n".join(json.dumps({"step": s, "total": 1.0, "along_sup_n": 5}) for s in (50, 100)) + "\n", encoding="utf-8")
    summ = {"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}}}
    bad = ar.along_sup_problems(summ, str(log), 1.0, "swap", "own")
    assert any("carries no `along_sup` value" in x for x in bad), bad


def test_mm_records_gate_checks_prereg_and_go_on_given_paths(tmp_path):               # R01, R02
    RG = _load("rg_mm_r01", RG_PATH)
    msha = RG.EXPECT_PREFIX + "0" * (64 - len(RG.EXPECT_PREFIX))
    bad = RG.problems(rec_dir=str(tmp_path), msha=msha, tree_ok=None, prereg=(str(tmp_path / "no_prereg.md"), str(tmp_path / "no_prereg.sha256")),
                      go=str(tmp_path / "no_go.json"), argv_dir=str(tmp_path))
    assert any(x.startswith("no prereg ") for x in bad), bad
    assert any(x.startswith("no PI-go record ") for x in bad), bad


def test_mm_records_gate_refuses_another_manifest_prefix(tmp_path):                   # R04
    RG = _load("rg_mm_r04", RG_PATH)
    bad = RG.problems(rec_dir=str(tmp_path), msha="0" * 64, tree_ok=None, go_checks=False)
    assert any(f"not {RG.EXPECT_PREFIX}" in x for x in bad), bad
    good = RG.problems(rec_dir=str(tmp_path), msha=RG.EXPECT_PREFIX + "0" * 56, tree_ok=None, go_checks=False)
    assert not any(f"not {RG.EXPECT_PREFIX}" in x for x in good), good


# ------------------------------------------------------------------------------------------------ MM 2026-12-12, kit14: three chain fixes found in the B-s run
def test_mm13_tail_green_reads_this_attempt_only(tmp_path):
    CH = _load("run_bsm_chain_mm13a", CHAIN_PATH)
    log = tmp_path / "x.log"
    log.write_text("1 failed, 50 passed in 3 s\n", encoding="utf-8")
    start = log.stat().st_size
    with open(log, "a", encoding="utf-8") as f:
        f.write("51 passed in 3 s\n")
    assert CH.tail_green(str(log))() is not None, "without a start the older FAILED line must still be read"
    CH._S0[str(log)] = start
    assert CH.tail_green(str(log))() is None
    CH._S0[str(log)] = log.stat().st_size
    assert CH.tail_green(str(log))() is not None, "an attempt that wrote nothing is not green"


def test_mm13_a_dead_train_folder_is_set_aside_only_when_it_is_empty_of_results(tmp_path):
    CH = _load("run_bsm_chain_mm13b", CHAIN_PATH)
    CH.L3 = str(tmp_path).replace("\\", "/")
    d = tmp_path / "runs" / "BSM_s0" / "train"
    assert CH.set_aside_dead_train("BSM_s0") is None                                  # nothing there: nothing to do
    d.mkdir(parents=True); (d / "argv.json").write_text("{}")
    assert CH.set_aside_dead_train("BSM_s0") is None and not d.exists()
    left = [p.name for p in (tmp_path / "runs" / "BSM_s0").iterdir()]
    assert len(left) == 1 and left[0].startswith("train_oom_")
    d.mkdir(); (d / "ckpt_last.pt").write_bytes(b"x")
    assert CH.set_aside_dead_train("BSM_s0") and d.exists(), "a folder with a checkpoint was moved"
    (d / "ckpt_last.pt").unlink(); (d / "train_log.jsonl").write_text("{}\n")
    assert CH.set_aside_dead_train("BSM_s0") and d.exists(), "a folder with log lines was moved"


def test_mm13_a_memory_error_in_the_trainers_own_log_is_retried(tmp_path, monkeypatch):
    CH = _load("run_bsm_chain_mm13c", CHAIN_PATH)
    CH.DONE, CH.OOM_COOLDOWN_S = str(tmp_path), 0
    monkeypatch.setattr(CH, "wait_commit", lambda *a, **k: None)
    tl, sl, calls = tmp_path / "train.log", tmp_path / "step.log", []

    class R:
        def __init__(self, rc): self.returncode = rc

    def run(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            tl.write_text("Traceback\nMemoryError\n"); return R(1)
        return R(0)
    monkeypatch.setattr(CH.subprocess, "run", run)
    CH.step("t", ["x"], str(sl), 0, oom_logs=(str(tl),), before_retry=lambda: None)
    assert len(calls) == 2
    calls.clear(); (tmp_path / "t.done").unlink(); tl.unlink()
    try:
        CH.step("t", ["x"], str(sl), 0, oom_logs=(str(tl),), before_retry=lambda: "holds a checkpoint")
        raise AssertionError("a refused set-aside must stop the chain")
    except CH.StepFail as e:
        assert "holds a checkpoint" in str(e) and len(calls) == 1


# ------------------------------------------------------------------------------------------------ kit14: one test per change of the BSM arm (brief items 1-10)
def _block(text, head):
    i = text.index(head)
    j = text.index("\nT6_TICKS = [1, 2, 3]\n", i)
    return text[i:j + 1]


def test_bs_bhd_l2b_t9_blocks_are_byte_identical_to_kit13s():                                              # brief 3: the other kinds' blocks stay byte-identical
    a = open(KIT13 + "/dscale10k_check_bs.py", encoding="utf-8", newline="").read()
    b = open(CHECKER_PATH, encoding="utf-8", newline="").read()
    bs_head = "# ------------------------------------------------------------------------------------------------ BS: the checker pins of PREREG_L2_BS4"
    assert _block(a, bs_head) in b, "the BS / BS4 block of kit13's checker is not in kit14's, byte for byte"
    heads = ["RECOV_V1 (T7): the checker pins", "SPEEDDB (T8): the checker pins", "DOSE (T9): the checker pins", "L2B: the checker pins of PREREG_L2_B", "BHD: the checker pins of PREREG_L2_BHD"]
    for h in heads:
        i = a.index(h)
        i = a.rindex("# ------", 0, i)
        j = a.index("# ------", i + 10)
        assert a[i:j] in b, f"the block {h!r} of kit13's checker is not in kit14's, byte for byte"
    assert b.count("BSM: the checker pins of PREREG_L2_BSM") == 1


def test_bsm_g_dvb_flag_without_an_entry_is_refused(ck, world):                                          # brief 3 (the checker itself refuses a flag without its G-DVB entry)
    assert ck.bsm_dvb_table_problems() == []
    for drop_flag in ("--along-sup-code", "--w-along-sup", "--along-sup-windows"):
        table = tuple(t for t in ck.BSM_DVB_FLAGS if t[0] != drop_flag)
        r = ck.bsm_dvb_table_problems(table=table)
        assert r and any(drop_flag in x for x in r), (drop_flag, r)
    assert ck.bsm_dvb_table_problems(new_flags=ck.BSM_NEW_FLAGS + ("--another-new-flag",)), "a new flag with no G-DVB entry was not refused"
    saved = ck.BSM_DVB_FLAGS
    try:
        ck.BSM_DVB_FLAGS = tuple(t for t in saved if t[0] != "--along-sup-code")                          # the argv names the flag, the G-DVB entry is removed: the checker must FAIL
        bad = ck.bsm_dvb_problems(ck.parse_argv(world["toks"]), world["sc"])
        assert any("--along-sup-code" in x and "no read-back entry" in x for x in bad), bad
        assert pins(world), "pins must read the removed entry as a failure"
    except AssertionError:
        raise
    finally:
        ck.BSM_DVB_FLAGS = saved
    assert ck.bsm_dvb_problems(ck.parse_argv(world["toks"]), world["sc"]) == []


def test_bsm_code_probe_is_required_with_both_kinds_of_row(ck):                                        # brief 4
    sc = good_sc()
    assert ck.bsm_code_probe_problems(sc) == [] and ck.bsm_selfcheck_problems(sc) == []
    for edit in ({"n_own_rows": 0}, {"n_label_rows": 0}, {"n_own_rows": None}, {"n_label_rows": True}, {"n_labelled": 0}, {"tol": 1e-3}, {"max_abs_term_diff": 1e-5}, {"p_gt": 1.0}, {"p_gt": None}):
        s = good_sc()
        s["along_sup_code_probe"].update(edit)
        bad = ck.bsm_code_probe_problems(s)
        assert bad and any("along_sup_code_probe" in x for x in bad), (edit, bad)
        assert ck.bsm_selfcheck_problems(s), edit
    s = good_sc()
    s.pop("along_sup_code_probe")
    assert any("has no along_sup_code_probe" in x for x in ck.bsm_code_probe_problems(s)) and ck.bsm_selfcheck_problems(s)
    s = good_sc()
    s["along_sup_code_probe"]["n_own_rows"] = 0
    assert any("n_own_rows reads 0" in x for x in ck.bsm_code_probe_problems(s)), "the n_own_rows bar is its own check"
    s = good_sc()
    s["along_sup_code_probe"]["n_label_rows"] = 0
    assert any("n_label_rows reads 0" in x for x in ck.bsm_code_probe_problems(s)), "the n_label_rows bar is its own check"


def test_a_bs_or_bs4_argv_under_a_bsm_name_is_refused(ck, l3chk):                                          # brief 10
    base, tmpl = l3chk.mapped_base(L3), l3chk.mapped_u_template(0, L3)
    pair = argv_of("T9_s0")
    bs = argv_of("BS_s0")
    bs_under = setf(bs, "--out", LA.out_path("BSM_s0"))                                                    # B-s's own argv, only the name moved: the mask at its default
    bs4 = json.load(open(KIT13 + "/records/arms/argv_BS4_s0.json"))["argv"]
    bs4_under = setf(bs4, "--out", LA.out_path("BSM_s0"))
    for nm, toks in (("BS", bs_under), ("BS4", bs4_under)):
        assert LA.verify_one("BSM_s0", toks), nm
        assert ck.rh_argv_problems(base, tmpl, toks, "BSM_s0", "causal_g1x"), nm
        assert ck.bsm_pair_problems(toks, pair, "BSM_s0", "causal_g1x"), nm
        assert ck.bsm_argv_pins(ck.parse_argv(toks), 0), nm
        assert pins({"ck": ck, "toks": toks, "pair": pair, "sc": good_sc(), "c5": good_c5(), "asup": good_asup()}), nm
    assert LA.verify_one("BSM_s0", LA.render("BSM_s0")) == []
    for arm in ("BS_s0", "BS4_s0"):
        assert LA.verify_one(arm, LA.render("BSM_s0")), f"{arm} is not a BSM arm"


def test_bsm_arm_run_tf_rule_and_code_lever_are_their_own_checks(AR, tmp_path):                           # brief 5
    log = tmp_path / "train_log.jsonl"
    good = {"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}}}
    _write_log(str(log), _GOOD_LOG)
    assert AR.along_sup_problems(good, str(log), 1.0, "swap", "own") == []
    bad = AR.along_sup_problems({"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap"}}}, str(log), 1.0, "swap", "own")
    assert any("summary levers.along_sup reads" in x for x in bad), bad
    bad = AR.along_sup_problems(good, str(log), 1.0, "swap", "any")
    assert any("--along-sup-code reads" in x for x in bad), bad
    for n_pos, ok in ((60, True), (50, True), (49, False), (0, False)):
        rows = [{**r, "along_sup_tf": (3 if i < n_pos else 0)} for i, r in enumerate(_GOOD_LOG)]
        _write_log(str(log), rows)
        bad = AR.along_sup_problems(good, str(log), 1.0, "swap", "own")
        assert (bad == []) == ok, (n_pos, bad)
        assert ok or any("along_sup_tf" in x for x in bad), (n_pos, bad)
    _write_log(str(log), _GOOD_LOG[:59])
    assert any("step lines" in x for x in AR.along_sup_problems(good, str(log), 1.0, "swap", "own"))


def test_bsm_suite_compares_with_tree_bs_own_result_and_keeps_its_floors():                            # brief 6
    S = _load("bsm_suite_t", SUITE_PATH)
    assert S.BASE_JUNIT == "F:/TanitAD-scratch/rollhist/deepbank/bs_suite/new" and S.TREES == {"new": TREE_BSM, "base": TREE_BS}
    assert S.OUT == "F:/TanitAD-scratch/rollhist/deepbank/bsm_suite" and S.TMP == "C:/Users/Admin/deepbank/bsm_suite_tmp" and S.NEED_GIB >= 14.0 and S.NEED_F_GB >= 3.0
    base = {"tests.a::t1": "pass", "tests.a::t2": "pass", "tests.b::t3": "fail"}
    assert S.compare_maps(base, dict(base, **{"tests.new::n1": "pass"}))["regressions"] == []
    assert S.compare_maps(base, dict(base, **{"tests.a::t2": "fail"}))["regressions"] == ["tests.a::t2"]
    assert S.compare_maps(base, {k: v for k, v in base.items() if k != "tests.a::t1"})["missing_in_new"] == ["tests.a::t1"]
    assert S.compare_maps(base, dict(base, **{"tests.new::n1": "error"}))["new_test_failures"] == ["tests.new::n1"]
    src = open(SUITE_PATH, encoding="utf-8").read()
    assert 'startswith("tests.test_v8f_along_sup_code::")' in src and "!= 12" in src and 'startswith("b9ea2046")' in src and '"bsm_suite.py compare"' in src


def test_bsm_records_use_the_code_flag_and_strip_it_for_the_resume_smoke():                            # brief 7
    src = open(RECORDS_PATH, encoding="utf-8").read()
    assert src.count('argv[-2:] == ["--along-sup-code", "own"]') == 1 and src.count('base[-2:] == ["--along-sup-code", "own"]') == 1
    assert '"--w-along-sup", "--along-sup-windows", "--along-sup-code"):' in src, "the resume smoke (lever off, no DAgger flags) must not keep the mask flag: own with W 0 is refused by the trainer"
    assert 'TREE = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm"' in src
    for arm in LA.ARMS:
        t = json.load(open(f"{KIT14}/records/arms/argv_{arm}.json"))["argv"]
        assert t[-2:] == ["--along-sup-code", "own"] and LA.verify_one(arm, t) == []


def test_chain_cmd_rc_is_exactly_rc_n_and_the_paths_are_bsm_s():                                         # brief 8
    t = open(CMD_PATH, encoding="utf-8", errors="replace").read()
    assert "echo RC %ERRORLEVEL%> C:\\Users\\Admin\\deepbank\\bsm_chain.rc" in t, "the rc file must read exactly `RC <n>` (a space before > adds a trailing blank)"
    assert "bsm_chain.out" in t and "run_bsm_chain.py" in t and "kit14" in t and "bs4" not in t and "bs_chain" not in t
    CH = _load("run_bsm_chain_cmd", CHAIN_PATH)
    assert CH.ARMS == ("BSM_s0", "BSM_s1") and CH.DONE.endswith("/done_bsm") and CH.LOGS.endswith("/bsm_logs") and all(p.startswith("C:/Users/Admin/deepbank/bsm_") for p in CH.OWN_TEMP)
    src = open(CHAIN_PATH, encoding="utf-8").read()
    assert 'assert p.startswith(R + "/bsm_"), p' in src and "/bs_\"" not in src
    for need in ("own-attempt log bytes", ):
        pass
    assert "oom_logs=(f\"{L3}/runs/{arm}/train.log\",), before_retry=lambda arm=arm: set_aside_dead_train(arm)" in src and "f.seek(_S0.get(log, 0))" in src


def test_chain_training_steps_wait_for_15_gib_on_three_polls(monkeypatch):                               # brief 8
    CH = _load("run_bsm_chain_polls", CHAIN_PATH)
    seq = iter([20.0, 20.0, 10.0, 20.0, 20.0, 20.0])
    monkeypatch.setattr(CH, "free_commit_gib", lambda: next(seq))
    monkeypatch.setattr(CH.time, "sleep", lambda s: None)
    CH.wait_commit("t", 15.0, polls=3)
    assert next(seq, None) is None, "three consecutive readings >= 15 are needed; a dip to 10 restarts the count"
    seq2 = iter([8.0, 9.0, 20.0, 20.0])
    monkeypatch.setattr(CH, "free_commit_gib", lambda: next(seq2))
    CH.wait_commit("t", 8.0, polls=2)


def test_the_chain_bare_under_dash_I_without_a_go_refuses_and_runs_no_step_in_the_real_chain_wrapper(tmp_path):    # brief 10 (never the real chain)
    test_run_bsm_chain_under_dash_I_refuses_without_a_go_and_runs_no_step(tmp_path)


def test_bsm_tree_identity_on_stand_in_trees(tmp_path):                                                    # brief 2: tree_bsm == tree_bs except the trainer and the new test
    BT = _load("bsm_tree_t2", TREE_PATH)
    T, N = BT.TRAINER, BT.NEWTEST
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()

    def mk(name, files):
        for rel, txt in files.items():
            fp = tmp_path / name / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(txt)
        return str(tmp_path / name).replace("\\", "/")
    common = {"stack/x.py": "x", "taniteval/y.py": "y"}
    BT.full_shas = lambda: {T: sha("trainer v2"), N: sha("new test")}
    BT.TRAINER_BEFORE, BT.TRAINER_AFTER_PREFIX, BT.NEWTEST_PREFIX, BT.UNCHANGED, BT.SRC_MANIFEST_PREFIX = sha("trainer v1"), "", "", {}, ""
    BT.manifest = lambda root: ("1" if os.path.basename(root).startswith("src") else "2") * 64
    out = str(tmp_path / "o.json")
    src, dst = mk("src", {**common, T: "trainer v1"}), mk("dst", {**common, T: "trainer v2", N: "new test"})
    assert BT.main(src, dst, out) == 0 and json.load(open(out))["ok"] is True, "control: the exact two-file difference must read OK"
    cases = {
        "an_extra_changed_file": (src, mk("dst2", {**common, "stack/x.py": "changed", T: "trainer v2", N: "new test"})),
        "an_extra_new_file": (src, mk("dst5", {**common, T: "trainer v2", N: "new test", "stack/z.py": "z"})),
        "the_new_test_missing": (src, mk("dst4", {**common, T: "trainer v2"})),
        "a_wrong_trainer_in_dst": (src, mk("dst6", {**common, T: "trainer v3", N: "new test"})),
        "a_src_trainer_that_is_not_tree_bs_s": (mk("src3", {**common, T: "trainer v1 edited"}), dst),
        "a_file_only_in_src": (mk("src7", {**common, "stack/gone.py": "g", T: "trainer v1"}), dst),
        "the_trainer_unchanged": (mk("src8", {**common, T: "trainer v2"}), dst),
    }
    for k, (a, b) in cases.items():
        assert BT.main(a, b, out) == 1, f"tree identity case {k} read OK"
        assert json.load(open(out))["ok"] is False, k
