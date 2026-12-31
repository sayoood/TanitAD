"""Tests of card ADD154's judgement and that its read modules import (asserted source replacements hold). Synthetic only."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import combine_headconst as C  # noqa: E402


def cell(lo, hi):
    return {"interval": [lo, hi], "per_seed": [0, 0, 0], "pooled": (lo + hi) / 2}


LO, NS, HI = cell(-0.02, -0.005), cell(-0.01, 0.01), cell(0.002, 0.02)


def blk(u, c):
    return {"headway": {"U": u, "C": c, "F": NS}}


def test_names():
    assert C.name_of(blk(LO, NS), blk(NS, NS))[0] == "HEADCONST10K-SCENE-CARRIED"
    assert C.name_of(blk(NS, NS), blk(NS, LO))[0] == "HEADCONST10K-SCENE-CARRIED"
    assert C.name_of(blk(NS, NS), blk(HI, LO))[0] == "HEADCONST10K-CONSTANT-BETTER"           # age C lower but age U higher: no scene clause
    assert C.name_of(blk(NS, HI), blk(NS, NS))[0] == "HEADCONST10K-CONSTANT-BETTER"
    assert C.name_of(blk(NS, NS), blk(NS, NS))[0] == "HEADCONST10K-CONSTANT-EXPLAINS"
    assert C.name_of(blk(LO, HI), blk(NS, NS))[0] == "HEADCONST10K-SCENE-CARRIED"             # the card: U LOWER alone carries


def test_beside_words():
    assert C.beside_word("VM", blk(NS, NS), blk(NS, NS))[0] == "HEADCONST10K-M1-CONSTANT-EXPLAINS"
    assert C.beside_word("VM", blk(LO, NS), blk(NS, NS))[0] == "HEADCONST10K-M1-SCENE-CARRIED"
    assert C.beside_word("HE", blk(HI, NS), blk(LO, NS))[0] == "HEADCONST10K-HB-U-HIGHER"
    assert C.beside_word("HV", blk(NS, LO), blk(NS, NS))[0] == "HEADCONST10K-HV-U-NOT-SEPARATED"


def test_modules_import():
    import importlib
    g = importlib.import_module("read_headconst10k")
    assert g.RD.PAIRS == {"VK": ("H_RQ50KV1", "H_RQ50KKH"), "VM": ("H_RQ50KV1", "H_RQ50KM1"), "HE": ("H_RQ50KHB", "H_RQ50KE1"), "HV": ("H_RQ50KHB", "H_RQ50KV1")}
    assert "c_k1" in g.RD.evaluate.__code__.co_names and set(g.TABLES) == set(g.PIN_OF)
    p = importlib.import_module("read_headconst10k_p30")
    assert "c_fed_card" in p.E.evaluate.__code__.co_names
    want = {"VK": ("H_RQ50KV1_P30", "H_RQ50KKH_P30", 2), "VM": ("H_RQ50KV1_P30", "H_RQ50KM1_P30", 2), "HE": ("H_RQ50KHB_P30", "H_RQ50KE1_P30", 1), "HV": ("H_RQ50KHB_P30", "H_RQ50KV1_P30", 2)}
    for k, (n, pt, nt) in want.items():
        p.configure(k)
        assert p.M.R3_PAIR == (n, pt) and len(p.TABLES) == nt and set(p.M.WRAPPER_OF) == set(p.TABLES)
        assert p.E.SPEC[pt][0] == ("RR" if pt == "H_RQ50KE1_P30" else "RRe")
