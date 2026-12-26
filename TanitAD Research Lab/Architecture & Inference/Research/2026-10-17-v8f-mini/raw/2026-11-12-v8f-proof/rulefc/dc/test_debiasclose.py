"""Tests of card ADD159: the name rule, control d0, the reader-pairing check (with its deliberate regression: the old-pairing queue must fail), the queue's rows,
and that the read modules import (asserted source replacements hold). Synthetic or argv-only; no rollout data."""
import importlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import combine_debiasclose as C  # noqa: E402
import dc_common as DC  # noqa: E402


def cell(lo, hi):
    return {"interval": [lo, hi], "per_seed": [0, 0, 0], "pooled": (lo + hi) / 2}


LO, NS, HI = cell(-0.02, -0.005), cell(-0.01, 0.01), cell(0.002, 0.02)
OK = {f: "NOT-SEPARATED" for f in C.FAMS}


def blk(u, c, f, fams=OK):
    return {"headway": {"U": u, "C": c, "F": f}, "families": fams}


def test_names():
    assert C.name_of(blk(NS, NS, LO), blk(NS, NS, NS))[0] == "DEBIASCLOSE10K-ADOPT"
    assert C.name_of(blk(LO, NS, LO), blk(NS, LO, LO))[0] == "DEBIASCLOSE10K-ADOPT"
    assert C.name_of(blk(NS, NS, LO), blk(NS, NS, HI))[0] == "DEBIASCLOSE10K-NOT-REPLICATED"   # F higher at age
    assert C.name_of(blk(NS, NS, NS), blk(NS, NS, LO))[0] == "DEBIASCLOSE10K-NOT-REPLICATED"   # F not lower at eval-141
    assert C.name_of(blk(HI, NS, LO), blk(NS, NS, LO))[0] == "DEBIASCLOSE10K-WORSE"
    assert C.name_of(blk(NS, NS, LO), blk(NS, HI, LO))[0] == "DEBIASCLOSE10K-WORSE"
    assert C.name_of(blk(NS, NS, LO, dict(OK, LATERAL="WORSE")), blk(NS, NS, LO))[0] == "DEBIASCLOSE10K-WORSE"


def test_d0():
    hw = {"U": NS, "C": NS, "F": LO}
    hk = {"beside": {"HV": {"grid141_headway": hw, "P30_headway": hw}}}
    assert C.d0({"headway": hw}, {"headway": hw}, hk)["PASS"]
    assert not C.d0({"headway": dict(hw, F=NS)}, {"headway": hw}, hk)["PASS"]


def _q(name):
    p = os.path.join(HERE, name)
    s = importlib.util.spec_from_file_location(name[:-3], p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def _argvs(q, arms):
    return {(r["name"], r["m"]): r["argv"] for r in q.build_runs() if r["name"] in arms}


def test_reader_pairing_and_regression():
    new = ("H_RQ50KHBX", "H_RQ50KHBX_P30", "H_RQ50KV1X", "H_RQ50KV1X_P30")
    q = _q("box2_debiasclose_queue.py")
    assert DC.check_argvs(_argvs(q, new), new, ())["PASS"]
    bad = _q("box2_debiasclose_queue_OLDPAIR.py")                       # deliberate regression: the partners' pairing 0, 1, 0
    assert not DC.check_argvs(_argvs(bad, new), new, ())["PASS"]
    hk = _q(os.path.join("..", "hk", "box2_headconst_queue.py"))
    part = ("H_RQ50KHB", "H_RQ50KHB_P30")
    assert DC.check_argvs(_argvs(hk, part), (), part)["PASS"]
    assert not DC.check_argvs(_argvs(hk, part), part, ())["PASS"]      # partners read as new must fail


def test_queue_rows():
    q = _q("box2_debiasclose_queue.py")
    runs = q.build_runs()
    assert [r["arm"] for r in runs[:4]] == ["H_RQ50KHBX_s0", "H_RQ50KHBX_P30_s0", "H_RQ50KV1X_s0", "H_RQ50KV1X_P30_s0"] and len(runs) == 12
    assert {r["table"] for r in runs} == {"hb", "head"}


def test_modules_import():
    g = importlib.import_module("read_debiasclose10k")
    assert g.RD.PAIRS == {"DX": ("H_RQ50KHBX", "H_RQ50KV1X"), "RV": ("H_RQ50KV1X", "H_RQ50KV1"), "RB": ("H_RQ50KHBX", "H_RQ50KHB"), "DO": ("H_RQ50KHB", "H_RQ50KV1")}
    assert g.RD.c_k1 is g.c_k1 and g.RD.CARD == "PREREG_V8F_PROOF_ADD159"
    p = importlib.import_module("read_debiasclose10k_p30")
    for k, (n, pt) in {"DX": ("H_RQ50KHBX_P30", "H_RQ50KV1X_P30"), "RV": ("H_RQ50KV1X_P30", "H_RQ50KV1_P30"), "RB": ("H_RQ50KHBX_P30", "H_RQ50KHB_P30"), "DO": ("H_RQ50KHB_P30", "H_RQ50KV1_P30")}.items():
        p.configure(k)
        assert p.M.R3_PAIR == (n, pt) and len(p.P.TABLES) == 2 and set(p.M.WRAPPER_OF) == {n, pt} and p.E.CARD == "PREREG_V8F_PROOF_ADD159"
        assert p.E.c_k1 is p.c_k1 and p.E.judge is p.judge
