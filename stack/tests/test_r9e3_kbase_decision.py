"""test_r9e3_kbase_decision.py -- the MM decision of 2026-11-29 on what K-BASE "reproduces" means (`r9e3_kbase.py`).  CPU, stdlib only.

EVERY NUMERIC LEAF equal at tolerance 0; provenance-only string leaves excluded by an explicit LISTED set of exact paths, never a pattern.  Deliberate-regression arms: a numeric leaf off by
1e-12, an unlisted string leaf, a listed path that is ONE-SIDED or no longer a string, and a path that only looks like a listed one => each is a difference.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[1] / "ops" / "r9e3_read"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))
import r9e3_kbase as KB  # noqa: E402

BASE = {"generated": "2026-10-20T10:17:20", "tree": "C:/a/tree", "note": "frozen",
        "input_files": {"S2|s0": {"dir": "C:/a/p0", "sha256": "ab"}, "S2|s1": {"dir": "C:/a/p1", "sha256": "cd"}, "S6|s0": {"dir": "C:/a/s0", "n": 3}, "S6|s1": {"dir": "C:/a/s1", "n": 3}},
        "g": [0.963, 0.619], "rows": {"os": 0.2569589991715622}}


def _re():
    r = copy.deepcopy(BASE)
    r["generated"], r["tree"] = "2026-11-08T17:51:09", "C:/t/scratch/tree"
    for k in r["input_files"]:
        r["input_files"][k]["dir"] = "C:/t/scratch/" + k
    return r


def test_the_allow_set_is_exactly_the_six_measured_paths():
    assert KB.PROVENANCE_ALLOW == {"/generated", "/tree", "/input_files/S2|s0/dir", "/input_files/S2|s1/dir", "/input_files/S6|s0/dir", "/input_files/S6|s1/dir"}


def test_provenance_only_differences_still_reproduce_and_are_recorded():
    c = KB.compare(BASE, _re())
    assert c["reproduces"] is True and c["max_abs_diff"] == 0.0 and c["tol"] == 0.0 and c["n_differing_keys"] == 0
    assert c["numeric_leaves"] == 5
    assert {e["path"] for e in c["provenance_excluded"]} == set(KB.PROVENANCE_ALLOW)


@pytest.mark.parametrize("mut, why", [
    (lambda r: r.__setitem__("rows", {"os": 0.2569589991715622 + 1e-12}), "a numeric leaf off by 1e-12 at tolerance 0"),
    (lambda r: r.__setitem__("g", [0.963, 0.6190000001]), "a numeric leaf in a list"),
    (lambda r: r.__setitem__("note", "refrozen"), "an unlisted string leaf"),
    (lambda r: r["input_files"]["S2|s0"].__setitem__("sha256", "zz"), "a sha256 string is evidence, not provenance"),
    (lambda r: r.__setitem__("generated", 1.0), "a listed path that is no longer a string"),
    (lambda r: r.pop("tree"), "a listed path that is ONE-SIDED"),
    (lambda r: r["input_files"].__setitem__("S2|s2", {"dir": "x"}), "a new key under input_files"),
])
def test_RED_anything_else_is_a_difference(mut, why):
    r = _re()
    mut(r)
    c = KB.compare(BASE, r)
    assert c["reproduces"] is False and c["n_differing_keys"] >= 1, why


def test_RED_a_pattern_is_not_an_allow_set():
    b, r = copy.deepcopy(BASE), _re()
    b["input_files"]["S2|s2"] = {"dir": "C:/a/p2"}
    r["input_files"]["S2|s2"] = {"dir": "C:/t/p2"}                                    # looks like the listed ".../dir" leaves, is not one of them
    assert KB.compare(b, r)["reproduces"] is False


def test_build_with_the_decision(tmp_path):
    banked, rederived, reg = tmp_path / "b.json", tmp_path / "r.json", tmp_path / "reg.sha256"
    banked.write_text(json.dumps(BASE), encoding="utf-8")
    rederived.write_text(json.dumps(_re()), encoding="utf-8")
    reg.write_text(KB.sha256_file(banked) + "\n", encoding="utf-8")
    d = KB.build(reg, banked, rederived)
    assert d["sha256_match"] is True and d["forward_refit_reproduces"] is True and d["sha256_rederived"] != d["sha256_banked"]
