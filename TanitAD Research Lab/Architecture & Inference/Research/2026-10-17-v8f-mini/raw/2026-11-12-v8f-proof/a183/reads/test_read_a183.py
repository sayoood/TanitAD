"""Tests of read_acfam_a183.py (derived from read_acfam.py): the derivation changed only the arm/card tables and labels, the pinned module sha is still asserted, and a missing-dump pull reads as NOT-READ per family
(no crash, no silent drop). Run: python -I -m pytest test_read_a183.py"""
import difflib, hashlib, importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "F:/TanitAD-scratch/v8proof/anticopy/read2/read_acfam.py"
DST = os.path.join(HERE, "read_acfam_a183.py")
import pytest


def load():
    sys.path.insert(0, os.path.dirname(SRC))
    spec = importlib.util.spec_from_file_location("read_acfam_a183_t", DST); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_derived_from_the_recorded_source():
    assert hashlib.sha256(open(SRC, "rb").read()).hexdigest() == "3ea258be2324ff39462cadee3a1e8dfa10078a538b90f217822fd25046bd2ad7"
    a = open(SRC, encoding="utf-8").read().splitlines(); b = open(DST, encoding="utf-8").read().splitlines()
    changed = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    assert 0 < len(changed) <= 30, len(changed)                # a handful of table / label lines, nothing structural
    for l in changed:
        assert any(k in l for k in ("LEVER_PAIRS", "CARDS", "SEEDS_ALL", "reader", "s_arms", "Pairs:", "READ_ACFAM", "read_acfam", "Original docstring", "Primary pair", "Derived", "cards", "four-family", "ADD156", "ADD174", "RKHI")), l[:120]


def test_tables_and_pinned_module():
    m = load()
    assert m.LEVER_PAIRS == {"INTW-CTLrW": ("INTW", "CTLrW"), "INTW-INT": ("INTW", "INT"), "CTLrW-CTLr": ("CTLrW", "CTLr"), "INTW-CTLr": ("INTW", "CTLr")}
    assert m.FLOOR_PAIR == ("CTLb", "CTL") and m.CARDS == {"ADD183": {"named": "INTW-CTLrW", "beside": ["INTW-INT", "CTLrW-CTLr", "INTW-CTLr"]}}
    assert m.SEEDS_ALL == {"INTW": (0, 1), "CTLrW": (0, 1), "INT": (0, 1), "CTLr": (0, 1), "CTL": (0, 1), "CTLb": (0,)} and m.B_BOOT == 2000
    assert m.MODULE_SHA == "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73"
    with pytest.raises(SystemExit):                                 # a wrong module file is refused
        m.load_module(DST)


def test_empty_pull_reads_not_read_per_family(tmp_path):
    m = load()
    a = m.parse(["--pull", str(tmp_path / "pull"), "--out", str(tmp_path / "out"), "--skip-strategic"])
    os.makedirs(a.pull)
    res = m.build(a)
    for nm in ("INTW-CTLrW", "INTW-INT", "CTLrW-CTLr", "INTW-CTLr"):
        for f in ("LONGITUDINAL", "LATERAL", "TACTICAL"):
            assert res["families"][f][nm]["status"] == "NOT-READ" and "absent" in res["families"][f][nm]["reason"]
    assert res["bar3"]["ADD183"]["PASS_or_FAIL"] == "INCOMPLETE" and res["floor"].get("note")
    assert set(res["inventory"]) == {"AC_INTW_s0", "AC_INTW_s1", "AC_CTLrW_s0", "AC_CTLrW_s1", "AC_INT_s0", "AC_INT_s1", "AC_CTLr_s0", "AC_CTLr_s1", "AC_CTL_s0", "AC_CTL_s1", "AC_CTLb_s0"}
