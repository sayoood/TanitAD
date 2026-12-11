"""test_t8_gate.py -- CPU, synthetic only (no GPU, no training, no real mint): the speed_v1 (T8) launch-gate kit (t8_argv, patch_t8 -> dscale10k_check_t8, t8_c5, t8_chk, t8_evidence, t8_arm_run, run_t8_chain).
Run as a WHOLE FILE.  Env T8_CHECKER_PATH points the checker tests at another copy of the derived checker (the mutant run: run_t8_mutants.py).
Every mutant is compared with a green control computed in the same breath: the control must read [] and the mutant must not.
The T6 / T7 behaviour of the derived checker is pinned two ways: (a) here, T6 / T7 arms read the same problems under the T8 checker as under kit7's T7 checker; (b) the chain runs kit7/test_t7_gate.py
against the T8 checker (env T7_CHECKER_PATH)."""
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest.mock as mk

import numpy as np
import pytest

sys.dont_write_bytecode = True
KIT8 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT7 = "F:/TanitAD-scratch/rollhist/deepbank/kit7"
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
L3 = "C:/Users/Admin/lever3"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TREE_RECOV = "C:/Users/Admin/deepbank/tree_recov"
TREE_DB = "C:/Users/Admin/deepbank/tree_db"
for p in (KIT8, KIT2, L3KIT):
    if p not in sys.path:
        sys.path.append(p)
import t8_argv as TA  # noqa: E402
import t8_c5 as C5  # noqa: E402

CHECKER_PATH = os.environ.get("T8_CHECKER_PATH", KIT8 + "/dscale10k_check_t8.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def ck():
    return _load("chk_t8_test", CHECKER_PATH)


@pytest.fixture(scope="module")
def ck7():
    return _load("chk_t7_ref", KIT7 + "/dscale10k_check_t7.py")


@pytest.fixture(scope="module")
def l3chk():
    import l3_chk
    return l3_chk


def argv_of(arm):
    return json.load(open(f"{L3}/runs/{arm}/argv.json"))["argv"]


def setf(t, f, v):
    t = list(t)
    t[t.index(f) + 1] = v
    return t


def drop(t, f):
    t = list(t)
    i = t.index(f)
    return t[:i] + t[i + 2:]


SC_SHA = "ab" * 32


def good_c5(arm="T8_s0", sha=SC_SHA):
    return {"schema": "t8-c5-v1", "arm": arm, "label": "speed_v1", "selfcheck_sha256": sha, "selfcheck_ok": True, "pass": True,
            "probe": {"steps": 200, "p": 1.0, "replaced_by_tick": {"1": 1500, "2": 1400, "3": 1300}, "draws_by_tick": {"1": 2000, "2": 2000, "3": 2000}},
            "consistency": {"sum_replaced_by_tick": 4300 + 40, "sum_n_label_replaced": 4300 + 40}}


@pytest.fixture()
def world(ck):
    """a T8_s0 world: the argv rendered from T6_s0's (in memory), the T6_s0 pair, a consistent synthetic speed_v1 selfcheck (T6_s0's real selfcheck edited), a good C5 record; everything else is real"""
    toks = TA.render("T8_s0")
    pair = argv_of("T6_s0")
    sc = copy.deepcopy(json.load(open(f"{L3}/runs/T6_s0/selfcheck/selfcheck.json")))
    sc["levers"]["dagger"].update({"dagger_label": "speed_v1", "dagger_label_cache": None, "dagger_mode": "swap", "dagger_base": "own"})
    sc["info"]["dagger"]["speed_label"] = {"labeller_module": "tanitad/data/v8f_recovery.py", "label": "speed_v1", "n_labelled": 700000, "n_emitted": 900000, "n_eligible": 1948062, "n_eligible_after": 1948062}
    sc["dagger_probe"]["rl_label_rows_changed"] = 33
    return {"ck": ck, "toks": toks, "pair": pair, "sc": sc, "c5": good_c5()}


def pins(w, toks=None, pair=None, root=TREE_RECOV, sc="default", c5="default", sha=SC_SHA):
    return w["ck"].t8_pins_problems(toks or w["toks"], pair or w["pair"], root, w["sc"] if sc == "default" else sc, "T8_s0", w["c5"] if c5 == "default" else c5, sha)


# ------------------------------------------------------------------------------------------------ argv
def test_t8_argv_selftest(capsys):
    assert TA.cmd_selftest() == 0
    out = capsys.readouterr().out
    assert '"T8_s0:mut_t6_argv_under_t8_name_refused": true' in out and "ZZ T8 ARGV SELFTEST PASS" in out


def test_t8_argv_rendered_files_verify():
    for arm in TA.ARMS:
        assert TA.verify_one(arm, json.load(open(f"{KIT8}/argv_{arm}.json"))["argv"]) == []
        assert TA.verify_one(arm, TA.render(arm)) == []


def test_checker_registers_t8_and_requires_its_pins(ck):
    assert ck.RH_ARMS["T8_s0"] == ("T8", 0) and ck.RH_ARMS["T8_s1"] == ("T8", 1)
    assert "C-T8-PINS" in ck.required_checks("T8_s0", "B") and "C-T8-PINS" in ck.required_checks("T8_s1", "B")
    assert "C-T8-PINS" not in ck.required_checks("T6_s0", "B") and "C-T8-PINS" not in ck.required_checks("T7_s0", "B")
    assert "C-T7-PINS" not in ck.required_checks("T8_s0", "B")
    assert "T8" in ck.L3_KINDS and ck.L3_STEPS["T8"] == 3000


def test_t6_t7_behaviour_unchanged_vs_t7_checker(ck, ck7, l3chk):
    """the T8 checker reads exactly the T7 checker's problems on every D3K / D9K / T6 / T7 arm, green and mutated"""
    for arm in ("D3K_s0", "D3K_s1", "D9K_s0", "D9K_s1", "T6_s0", "T6_s1", "T7_s0", "T7_s1"):
        assert ck.required_checks(arm, "B") == ck7.required_checks(arm, "B"), arm
    for arm, seed in (("T6_s0", 0), ("T6_s1", 1), ("T7_s0", 0), ("T7_s1", 1), ("D3K_s0", 0)):
        base, tmpl = l3chk.mapped_base(L3), l3chk.mapped_u_template(seed, L3)
        toks = argv_of(arm)
        muts = [toks, setf(toks, "--dagger-p", "0.3"), setf(toks, "--lr", "2e-4"), toks + ["--dagger-label", "speed_v1"], toks + ["--dagger-label-cache", "x.npz"], setf(toks, "--dagger-bank", f"{L3}/bank/s{seed}")]
        for m in muts:
            assert ck.rh_argv_problems(base, tmpl, m, arm, "causal_g1x") == ck7.rh_argv_problems(base, tmpl, m, arm, "causal_g1x"), (arm, m[-3:])
    # the pairs
    assert ck.l3_pair_problems(argv_of("T6_s0"), argv_of("D3K_s0"), "T6_s0", "causal_g1x") == ck7.l3_pair_problems(argv_of("T6_s0"), argv_of("D3K_s0"), "T6_s0", "causal_g1x")
    assert ck.l3_pair_problems(argv_of("T7_s0"), argv_of("T6_s0"), "T7_s0", "causal_g1x") == ck7.l3_pair_problems(argv_of("T7_s0"), argv_of("T6_s0"), "T7_s0", "causal_g1x")
    assert ck.l3_pair_problems(argv_of("T6_s0"), argv_of("T6_s1"), "T6_s0", "causal_g1x") == ck7.l3_pair_problems(argv_of("T6_s0"), argv_of("T6_s1"), "T6_s0", "causal_g1x")
    # the T7 pin helpers and constants are untouched
    assert ck.T7_LABEL == ck7.T7_LABEL and ck.T7_TREE_PINS == ck7.T7_TREE_PINS and ck.DATA_BIND_FLAGS == ck7.DATA_BIND_FLAGS


def test_c_argv_green_and_mutants(ck, l3chk, world):
    base, tmpl = l3chk.mapped_base(L3), l3chk.mapped_u_template(0, L3)
    w = world
    green = ck.rh_argv_problems(base, tmpl, w["toks"], "T8_s0", "causal_g1x")
    assert green == [], green
    muts = {
        "t6_argv_under_t8_name": w["pair"],                                    # the label defaults to `human`
        "label_human": setf(w["toks"], "--dagger-label", "human"),
        "label_kin_v1": setf(w["toks"], "--dagger-label", "kin_v1"),
        "label_recov_v1": setf(w["toks"], "--dagger-label", "recov_v1"),
        "cache_flag_added": list(w["toks"]) + ["--dagger-label-cache", "C:/Users/Admin/deepbank/recov_cache/s0_speed_v1.npz"],
        "mode_flag_added": list(w["toks"]) + ["--dagger-mode", "add"],
        "second_changed_flag": setf(w["toks"], "--lr", "2e-4"),
        "dose_0.05": setf(w["toks"], "--dagger-p", "0.05"),
        "dose_0.3": setf(w["toks"], "--dagger-p", "0.3"),
        "steps": setf(w["toks"], "--steps", "9000"),
        "lever3_bank": setf(w["toks"], "--dagger-bank", f"{L3}/bank/s0"),
        "out_is_t6": setf(w["toks"], "--out", f"{L3}/runs/T6_s0/train"),
    }
    for k, m in muts.items():
        assert ck.rh_argv_problems(base, tmpl, m, "T8_s0", "causal_g1x"), f"mutant {k} was not refused by C-ARGV"


def test_c_rh_pair_green_and_mutants(ck, world):
    w = world
    assert ck.l3_pair_problems(w["toks"], w["pair"], "T8_s0", "causal_g1x") == []
    muts = {
        "pair_is_itself": w["toks"],
        "second_flag_differs": setf(w["pair"], "--lr", "2e-4"),
        "pair_is_d3k": argv_of("D3K_s0"),
        "pair_is_t7": argv_of("T7_s0"),
        "pair_other_seed": argv_of("T6_s1"),
        "pair_already_names_the_label": list(w["pair"]) + ["--dagger-label", "speed_v1"],
        "arm_adds_a_cache_flag": None,
    }
    for k, m in muts.items():
        if m is None:
            assert ck.l3_pair_problems(list(w["toks"]) + ["--dagger-label-cache", "x.npz"], w["pair"], "T8_s0", "causal_g1x"), f"pair mutant {k} was not refused"
            continue
        assert ck.l3_pair_problems(w["toks"], m, "T8_s0", "causal_g1x"), f"pair mutant {k} was not refused"
    assert ck.l3_pair_problems(setf(w["toks"], "--seed", "9"), w["pair"], "T8_s0", "causal_g1x")


# ------------------------------------------------------------------------------------------------ C-T8-PINS
def test_pins_green(world):
    assert pins(world) == []


def test_pins_mutants_argv_bank_tree(ck, world):
    w = world
    assert pins(w) == []                                                       # the same-breath green control
    assert pins(w, toks=w["pair"]), "T6's argv under the T8 name was not refused"
    for lab in ("human", "kin_v1", "recov_v1"):
        assert pins(w, toks=setf(w["toks"], "--dagger-label", lab)), lab
    assert pins(w, toks=list(w["toks"]) + ["--dagger-label-cache", "x.npz"]), "a cache flag was not refused"
    assert pins(w, toks=setf(w["toks"], "--dagger-p", "0.05")), "dose 0.05 was not refused"
    assert pins(w, toks=setf(w["toks"], "--dagger-bank", f"{L3}/bank/s0")), "another bank was not refused"
    assert pins(w, toks=setf(w["toks"], "--dagger-bank-sha256", "ab" * 32))
    assert pins(w, root=TREE_DB), "tree_db's trainer under the T8 name was not refused"
    assert pins(w, sc=None)


def test_pins_bank_must_be_the_t6_bank_even_if_arm_and_pair_agree(ck, world, tmp_path):
    """isolation (the T7 basename lesson): arm AND pair both on a copy of the bank manifest under .../bank/s0 (not .../deepbank/bank/s0), sha256 matching that copy: the pair-equality and bank.json-hash clauses
    hold, so ONLY the .../deepbank/bank/sK clause can refuse it"""
    w = world
    assert pins(w) == []
    d = str(tmp_path).replace("\\", "/") + "/bank/s0"
    os.makedirs(d)
    shutil.copy("C:/Users/Admin/deepbank/bank/s0/bank.json", d + "/bank.json")
    sha = hashlib.sha256(open(d + "/bank.json", "rb").read()).hexdigest()
    toks = setf(setf(w["toks"], "--dagger-bank", d), "--dagger-bank-sha256", sha)
    pair = setf(setf(w["pair"], "--dagger-bank", d), "--dagger-bank-sha256", sha)
    p = pins(w, toks=toks, pair=pair)
    assert p and all("is not the T6 pair's" in x for x in p), p


def test_pins_tree_basename_isolated(ck, world, tmp_path):
    """the three code files of tree_recov under another tree name: ONLY the basename check can refuse it"""
    w = world
    assert pins(w) == []
    td = str(tmp_path / "tb")
    os.makedirs(td, exist_ok=True)
    try:
        other = td.replace("\\", "/") + "/tree_other"
        for rel in ck.T7_TREE_PINS:
            os.makedirs(os.path.dirname(f"{other}/{rel}"), exist_ok=True)
            shutil.copy(f"{TREE_RECOV}/{rel}", f"{other}/{rel}")
        p = pins(w, root=other)
        assert p and all("is not tree_recov" in x for x in p), p
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_pins_mutants_selfcheck(ck, world):
    w = world
    assert pins(w) == []
    edits = {
        "eligibility_widened": lambda s: s["info"]["dagger"]["speed_label"].update(n_eligible_after=s["info"]["dagger"]["speed_label"]["n_eligible"] + 1),
        "eligibility_narrowed": lambda s: s["info"]["dagger"]["speed_label"].update(n_eligible_after=s["info"]["dagger"]["speed_label"]["n_eligible"] - 1),
        "lever_label_human": lambda s: s["levers"]["dagger"].update(dagger_label="human"),
        "lever_label_recov": lambda s: s["levers"]["dagger"].update(dagger_label="recov_v1"),
        "label_record_human": lambda s: s["info"]["dagger"]["speed_label"].update(label="human"),
        "no_label_lever": lambda s: s["levers"]["dagger"].pop("dagger_label"),
        "cache_lever_set": lambda s: s["levers"]["dagger"].update(dagger_label_cache="C:/x.npz"),
        "cache_sha_lever_set": lambda s: s["levers"]["dagger"].update(dagger_label_cache_sha256="0" * 64),
        "cache_block_in_record": lambda s: s["info"]["dagger"]["speed_label"].update(label_cache={"read": True}),
        "probe_fail": lambda s: s["dagger_probe"].update({"pass": False}),
        "label_never_reaches_batch": lambda s: s["dagger_probe"].update(rl_label_rows_changed=0),
        "no_rl_key": lambda s: s["dagger_probe"].pop("rl_label_rows_changed"),
        "no_labels_emitted": lambda s: s["info"]["dagger"]["speed_label"].update(n_emitted=0),
        "no_label_record": lambda s: s["info"]["dagger"].pop("speed_label"),
    }
    for k, e in edits.items():
        sc = copy.deepcopy(w["sc"])
        e(sc)
        assert pins(w, sc=sc), f"selfcheck mutant {k} was not refused"
        assert pins(w) == []                                                   # the control is unmoved


def test_pins_mutants_c5(world):
    w = world
    assert pins(w) == []
    assert pins(w, c5=None), "a missing C5 record was not refused"
    for tick in ("1", "2", "3"):
        c5 = copy.deepcopy(w["c5"])
        c5["probe"]["replaced_by_tick"][tick] = 0
        assert pins(w, c5=c5), f"C5 with 0 replaced rows at tick {tick} was not refused"
    c5 = copy.deepcopy(w["c5"])
    del c5["probe"]["replaced_by_tick"]["3"]
    assert pins(w, c5=c5), "C5 with no tick-3 entry was not refused"
    for edit in (lambda c: c.update(selfcheck_sha256="cd" * 32), lambda c: c.update(arm="T8_s1"), lambda c: c.update(label="recov_v1"), lambda c: c.update(schema="x"),
                 lambda c: c["consistency"].update(sum_replaced_by_tick=1), lambda c: c["consistency"].update(sum_n_label_replaced=0, sum_replaced_by_tick=0),
                 lambda c: c["probe"].update(steps=0), lambda c: c["probe"].update(p=0.5), lambda c: c.update(selfcheck_ok=False)):
        c5 = copy.deepcopy(w["c5"])
        edit(c5)
        assert pins(w, c5=c5)
    assert pins(w, sha=None), "a C5 record with no selfcheck to bind to was not refused"
    c5 = copy.deepcopy(w["c5"])
    c5["pass"] = True
    c5["probe"]["replaced_by_tick"]["3"] = 0
    assert pins(w, c5=c5), "the record's own pass flag must not decide: the checker recomputes from the counts"


def test_bank_ticks_pin_applies_to_t8(ck):
    bank = "C:/Users/Admin/deepbank/bank/s0"
    assert ck.t6_ticks_problems(bank, "T8") == []                                     # the same-breath green control: the T6 bank has ticks [1, 2, 3]
    b = json.load(open(bank + "/bank.json", encoding="utf-8"))
    for ticks in ([1, 2], None, [1, 2, 3, 4]):
        m = copy.deepcopy(b)
        m.setdefault("common", {})["ticks"] = ticks
        assert ck.t6_ticks_problems(bank, "T8", m), f"a T8 bank with ticks {ticks!r} was not refused"


# ------------------------------------------------------------------------------------------------ the C5 recorder
def test_c5_pure_functions():
    d, r = C5.replaced_by_tick([0, 1, 2, -1, 2], np.array([1, 2, 3]), np.array([0, -1, 5]))
    assert d == {1: 1, 2: 1, 3: 2} and r == {1: 1, 3: 2}
    assert C5.replaced_by_tick([], np.array([1]), np.array([0])) == ({}, {})
    assert C5.merge_counts({1: 2}, {1: 3, 2: 1}, {"3": 4}) == {1: 5, 2: 1, 3: 4}
    assert C5.verdict({1: 5, 2: 5, 3: 1}, 11, True, 200) is True
    assert C5.verdict({1: 5, 2: 5, 3: 0}, 10, True, 200) is False and C5.verdict({1: 5, 2: 5}, 10, True, 200) is False
    assert C5.verdict({1: 5, 2: 5, 3: 1}, 11, False, 200) is False and C5.verdict({1: 5, 2: 5, 3: 1}, 11, True, 0) is False


def _tiny_bank(DG, label_ticks):
    """3 clips x 4 windows, records for ticks 1, 2, 3, all ok; speed_v1 labels attached to the records whose tick is in label_ticks"""
    rows = [(ci, r, tick) for ci in range(3) for r in (40, 50, 60, 70) for tick in (1, 2, 3)]
    n = len(rows)
    ci, r, tick = (np.array([x[i] for x in rows]) for i in range(3))
    scal = ("ci", "t0", "tick", "j", "r", "e_lat", "dpsi", "reason")
    a = {k: np.zeros((n,) if k in scal else (n, 2, 3), DG.RECORD_FIELDS[k]) for k in DG.RECORD_FIELDS}
    a["ci"], a["r"], a["tick"], a["reason"], a["j"], a["t0"] = ci, r, tick, np.zeros(n, np.int8), r, r - 10 * tick
    a = {k: np.asarray(v, DG.RECORD_FIELDS[k]) for k, v in a.items()}
    b = DG.DaggerBank(a, {"clips": {}})
    has = np.isin(tick, label_ticks)
    slot = np.full(n, -1, np.int32)
    slot[has] = np.arange(int(has.sum()), dtype=np.int32)
    b.attach_recovery(slot, np.zeros((int(has.sum()), 30, 2)), {"emitted": int(has.sum())})
    return b


def _dg():
    for p in (TREE_RECOV + "/stack", TREE_RECOV + "/stack/scripts"):
        if p not in sys.path:
            sys.path.insert(0, p)
    from tanitad.data import v8f_dagger as DG
    return DG


def _stub_swap_rows(batch, rows, rec, **kw):
    return {"_nav_kept": 0, "_rl_n": int(np.asarray(rec["rl_has"]).sum()) if "rl_has" in rec else 0}


def _run_recorder(monkeypatch, tmp_path, label_ticks, probe_steps=30):
    """the REAL t8_c5.main with a fake trainer module whose main drives the REAL DaggerSwap.apply on a tiny bank (swap_rows stubbed: the tensor rebuild needs a full batch) and writes a selfcheck.json"""
    import torch
    DG = _dg()
    monkeypatch.setattr(DG, "swap_rows", _stub_swap_rows)
    bank = _tiny_bank(DG, label_ticks)
    out_dir = str(tmp_path / "sc")

    class FakeT:
        @staticmethod
        def main(argv):
            sw = DG.DaggerSwap(bank, p=1.0, seed=3)
            B = 24
            batch = {"ci": torch.arange(B) % 3, "t": torch.tensor([40, 50, 60, 70])[torch.arange(B) % 4], "p10f": torch.zeros(B, 2, 8)}
            sw.apply(batch, 0, p=0.0)
            sw.apply(batch, 1, p=1.0)
            json.dump({"dagger_probe": {"pass": True}, "argv_sha": "x"}, open(os.path.join(argv[argv.index("--out") + 1], "selfcheck.json"), "w"))
            return 0
    monkeypatch.setitem(sys.modules, "v8f_mini_train", FakeT)
    ap = str(tmp_path / "argv.json")
    json.dump({"argv": ["--arm", "M2b", "--out", "x", "--fit-join"]}, open(ap, "w"))
    rp = str(tmp_path / "res.json")
    monkeypatch.setattr(sys, "argv", ["t8_c5.py", ap, out_dir, rp, "--arm", "T8_s0", "--probe-steps", str(probe_steps)])
    monkeypatch.setenv("RH_TREE", TREE_RECOV)
    orig_apply = DG.DaggerSwap.apply
    rc = C5.main()
    assert DG.DaggerSwap.apply is orig_apply, "the recorder must restore DaggerSwap.apply"
    return rc, json.load(open(os.path.join(out_dir, "c5_t8.json"))), os.path.join(out_dir, "selfcheck.json")


def test_c5_recorder_end_to_end_green_and_tick3_mutant(ck, monkeypatch, tmp_path):
    rc, rec, scp = _run_recorder(monkeypatch, tmp_path, label_ticks=[1, 2, 3])
    assert rc == 0 and rec["pass"] is True, rec
    rt = rec["probe"]["replaced_by_tick"]
    assert all(rt.get(str(t), 0) > 0 for t in (1, 2, 3)) and rec["probe"]["steps"] == 30
    assert rec["consistency"]["sum_replaced_by_tick"] == rec["consistency"]["sum_n_label_replaced"] > 0
    sha = hashlib.sha256(open(scp, "rb").read()).hexdigest()
    assert rec["selfcheck_sha256"] == sha and rec["label"] == "speed_v1"
    assert ck.t8_c5_problems(rec, "T8_s0", sha) == []                           # the checker accepts the recorder's own record
    # mutant: the labeller leaves tick 3 unlabelled -> 0 replaced rows at tick 3 although tick-3 rows are drawn
    (tmp_path / "m").mkdir()
    rc2, rec2, scp2 = _run_recorder(monkeypatch, tmp_path / "m", label_ticks=[1, 2])
    assert rc2 != 0 and rec2["pass"] is False
    assert rec2["probe"]["draws_by_tick"].get("3", 0) > 0 and rec2["probe"]["replaced_by_tick"].get("3", 0) == 0
    sha2 = hashlib.sha256(open(scp2, "rb").read()).hexdigest()
    assert ck.t8_c5_problems(rec2, "T8_s0", sha2), "the checker did not refuse a record with 0 replaced rows at tick 3"


def test_c5_recorder_human_label_reads_zero(monkeypatch, tmp_path):
    """the zero control: a bank with no label attached (human) replaces exactly 0 rows at every tick"""
    import torch
    DG = _dg()
    monkeypatch.setattr(DG, "swap_rows", _stub_swap_rows)
    a = _tiny_bank(DG, [1, 2, 3])
    human = DG.DaggerBank(a.a, {"clips": {}})
    sw = DG.DaggerSwap(human, p=1.0, seed=3)
    B = 24
    batch = {"ci": torch.arange(B) % 3, "t": torch.tensor([40, 50, 60, 70])[torch.arange(B) % 4], "p10f": torch.zeros(B, 2, 8)}
    sw.apply(batch, 1, p=1.0)
    assert human.rl is None and sw.last["n_label_replaced"] == 0 and sw.last["n_selected"] > 0


# ------------------------------------------------------------------------------------------------ token binding
def test_token_requires_the_t8_pins(ck, world, tmp_path):
    w = world
    b, bad = ck.binding("T8_s0", "B", w["toks"], TREE_RECOV, "TREE_RECOV@4097a89e+speed_v1_T8", {})
    assert not bad, bad
    checks = {c: {"pass": True} for c in ck.required_checks("T8_s0", "B")}
    path = str(tmp_path / "gate_gatetok.json")
    ck.write_token(path, b, checks, "T8_s0")
    assert ck.token_problems(path, "T8_s0", "B", w["toks"], TREE_RECOV, "TREE_RECOV@4097a89e+speed_v1_T8") == []
    assert ck.token_problems(path, "T8_s0", "B", w["toks"], TREE_DB, "TREE_RECOV@4097a89e+speed_v1_T8")          # tree_db's trainer: not this token
    assert ck.token_problems(path, "T8_s0", "B", setf(w["toks"], "--dagger-label", "human"), TREE_RECOV, "TREE_RECOV@4097a89e+speed_v1_T8"), "a token for another argv was accepted"
    with pytest.raises(ValueError):
        ck.write_token(str(tmp_path / "t2.json"), b, {k: v for k, v in checks.items() if k != "C-T8-PINS"}, "T8_s0")


# ------------------------------------------------------------------------------------------------ run-record check
def test_run_record_check(tmp_path):
    import t8_arm_run as AR
    root = str(tmp_path).replace("\\", "/")
    d = f"{root}/runs/T8_s0/train"
    os.makedirs(d)
    good = {"done": True, "steps": 3000, "dagger_label_replaced": 15000, "dagger_n": 15500,
            "selfcheck": {"info": {"dagger": {"speed_label": {"label": "speed_v1", "n_eligible": 100, "n_eligible_after": 100}}}}}
    json.dump(good, open(f"{d}/summary.json", "w"))
    assert AR.run_record_problems("T8_s0", root) == []
    for k, v in (("dagger_label_replaced", 0), ("dagger_label_replaced", None), ("dagger_n", 0), ("steps", 2999), ("done", False)):
        m = copy.deepcopy(good)
        m[k] = v
        json.dump(m, open(f"{d}/summary.json", "w"))
        assert AR.run_record_problems("T8_s0", root), f"run record with {k}={v!r} was not a FAIL"
    for edit in (lambda m: m["selfcheck"]["info"]["dagger"]["speed_label"].update(n_eligible_after=120), lambda m: m["selfcheck"]["info"]["dagger"]["speed_label"].update(label="human"),
                 lambda m: m["selfcheck"]["info"]["dagger"]["speed_label"].update(label_cache={"read": True}), lambda m: m.pop("dagger_label_replaced")):
        m = copy.deepcopy(good)
        edit(m)
        json.dump(m, open(f"{d}/summary.json", "w"))
        assert AR.run_record_problems("T8_s0", root)
    os.remove(f"{d}/summary.json")
    assert AR.run_record_problems("T8_s0", root)                                          # no record is a FAIL


# ------------------------------------------------------------------------------------------------ evidence (the reuse decision)
def _ev_cmd(out, recs=None):
    ue = f"{L3KIT}/inputs/records/dscale10k/gate/evidence_UE_s0.json"
    cmd = [PY, "-I", KIT8 + "/t8_evidence.py", "--arm", "T8_s0", "--tree", TREE_RECOV, "--ue-evidence", ue, "--out", str(out)]
    return cmd + (["--records", str(recs)] if recs else [])


def test_evidence_reuses_t7_records_only_for_the_identical_tree(tmp_path):
    out = tmp_path / "ev.json"
    r = subprocess.run(_ev_cmd(out), capture_output=True, text=True)
    assert r.returncode == 0 and "ZZ T8-EVIDENCE WRITTEN" in r.stdout, r.stdout + r.stderr
    ev = json.load(open(out))
    for g in ("G-EVAL", "G-CKPT", "G-SUITE"):
        assert ev[g]["pass"] is True and "REUSED" in ev[g]["origin"] and ev[g]["tree_manifest_sha256"] == ev["tree_manifest_sha256"]
    # a record of ANOTHER tree is refused, a missing record is refused
    recs = tmp_path / "recs"
    recs.mkdir()
    out2 = tmp_path / "ev2.json"
    r = subprocess.run(_ev_cmd(out2, recs), capture_output=True, text=True)
    assert r.returncode == 1 and "no G-EVAL record" in r.stdout and not out2.exists()
    for n in ("geval_t7", "gckpt_t7", "gsuite_t7"):
        json.dump({"pass": True, "tree_manifest_sha256": "0" * 64, "new_tree_manifest_sha256": "0" * 64, "n_regressions": 0}, open(recs / f"{n}.json", "w"))
    r = subprocess.run(_ev_cmd(out2, recs), capture_output=True, text=True)
    assert r.returncode == 1 and "names tree manifest" in r.stdout and not out2.exists()


# ------------------------------------------------------------------------------------------------ the PI-go record and the chain
def test_go_record_validation(tmp_path):
    import run_t8_chain as CH
    good = {"record": "PI_GO_T8", "arms": ["T8_s0", "T8_s1"], "steps": 3000, "granted_by": "PI", "granted_utc": "2026-12-05T08:00:00Z", "written_by": "MM", "scope": "GPU for the T8 chain, shared lock"}
    p = str(tmp_path / "go.json")
    json.dump(good, open(p, "w"))
    assert CH.go_problems(p) == []
    assert CH.go_problems(str(tmp_path / "absent.json"))
    open(p, "w").write("not json")
    assert CH.go_problems(p)
    muts = {"arms_one": {"arms": ["T8_s0"]}, "arms_other": {"arms": ["T8_s0", "T7_s1"]}, "steps": {"steps": 2000}, "written_by_agent": {"written_by": "agent"}, "granted_by": {"granted_by": "MM"},
            "bad_date": {"granted_utc": "yesterday"}, "future": {"granted_utc": "2099-01-01T00:00:00Z"}, "record": {"record": "PI_GO_T7"}, "empty_scope": {"scope": " "}, "extra_key": {"x": 1}}
    for k, m in muts.items():
        json.dump({**good, **m}, open(p, "w"))
        assert CH.go_problems(p), f"go-record mutant {k} was accepted"
    json.dump({k: v for k, v in good.items() if k != "scope"}, open(p, "w"))
    assert CH.go_problems(p)


def test_chain_plan_has_no_cache_steps_and_the_go_check_precedes_everything():
    import run_t8_chain as CH
    names = CH.plan()
    assert names[0] == "tree_identity" and not any("cache" in n for n in names)
    assert [n for n in names if n.startswith("train_")] == ["train_T8_s0", "train_T8_s1"]
    assert names.index("smoke_T8_s0") < names.index("dry_T8_s0") < names.index("mint_T8_s0") < names.index("train_T8_s0")
    src = open(KIT8 + "/run_t8_chain.py", encoding="utf-8").read()
    assert src.index("bad = go_problems()") < src.index("os.makedirs(DONE") < src.index('step("tree_identity"')
    for f in ("run_t8_chain.py", "t8_chk.py", "t8_arm_run.py", "t8_c5.py", "t8_gpu_smoke.py", "t8_evidence.py", "t8_tree.py", "patch_t8.py", "run_t8_mutants.py"):
        t = open(os.path.join(KIT8, f), encoding="utf-8").read()
        assert "open(GO_PATH" not in t and 'PI_GO_T8.json", "w"' not in t, f


# ------------------------------------------------------------------------------------------------ the patcher
def test_patched_checker_reproduces_byte_for_byte(tmp_path):
    out = str(tmp_path / "patch")
    os.makedirs(out, exist_ok=True)
    try:
        src = open(KIT8 + "/patch_t8.py", encoding="utf-8").read().replace('DST = KIT8 + "/dscale10k_check_t8.py"', f'DST = {out.replace(chr(92), "/")!r} + "/x.py"')
        p = out + "/p.py"
        open(p, "w", encoding="utf-8").write(src)
        r = subprocess.run([PY, p], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        if CHECKER_PATH == KIT8 + "/dscale10k_check_t8.py":
            assert open(out + "/x.py", "rb").read() == open(CHECKER_PATH, "rb").read()
    finally:
        shutil.rmtree(out, ignore_errors=True)
