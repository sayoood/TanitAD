"""Tests of card ADD154 amendment 1's generated queue against card ADD152's (synthetic, no data)."""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


Q = load("q_hk", os.path.join(HERE, "box2_headconst_queue.py"))
P = load("q_hc", os.path.join(HERE, "..", "hc", "box2_headclose_queue.py"))
ROOT = "D:/tanitad/rhacc10k"
TAB = {"H_RQ50KKH": "KHO", "H_RQ50KM1": "KM1", "H_RQ50KHB": "HB"}


def test_rows_and_chunks():
    runs = Q.build_runs(ROOT)
    assert len(runs) == 18
    for i, r in enumerate(runs):
        assert r["m"] == i // 6                                    # a chunk of six (--max-runs 6, 12, 18) is one model seed
    assert [r["name"] for r in runs[:6]] == ["H_RQ50KKH", "H_RQ50KKH_P30", "H_RQ50KM1", "H_RQ50KM1_P30", "H_RQ50KHB", "H_RQ50KHB_P30"]
    for r in runs:
        a = r["argv"]
        want = ROOT + "/inputs/headconst/%s_TABLE.npz" % TAB[r["name"].replace("_P30", "")]
        assert a[a.index("--closing-table") + 1] == want and ("--preroll-steps" in a) == r["name"].endswith("_P30")


def test_argv_equals_v1_apart_from_table_and_names():
    v1 = {r["arm"]: r for r in P.build_runs(ROOT)}
    for r in Q.build_runs(ROOT):
        part = r["arm"].replace(r["name"].replace("_P30", ""), "H_RQ50KV1")
        got = [x.replace(r["arm"], part) for x in r["argv"]]
        got[got.index("--closing-table") + 1] = ROOT + "/inputs/headclose/HEAD_TABLE.npz"
        assert got == v1[part]["argv"], r["arm"]


def test_pins():
    s = {Q.PINNED_SHA[k] for k in ("kho_table", "km1_table", "hb_table")}
    assert len(s) == 3 and all(len(x) == 64 for x in s)
    for k in ("wrapper_et", "head_table", "zero_table", "tool", "grid141", "gridp30", "join"):
        assert Q.PINNED_SHA[k] == P.PINNED_SHA[k]
