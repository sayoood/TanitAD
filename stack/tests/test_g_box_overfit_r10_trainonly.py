"""E1-REC5 (MM, 2026-12-06): the R10 TRAINING-ONLY heads (R10-BEV ``--r10-bev-sem``, R10-WPS ``--r10-wps``) are not built by the box overfit harness.

WHY (MEASURED on Thor 2026-12-06 17:32Z, bind_295195b6510c_nt-r10bev-s0/box.out): the harness refused at its build check -- ``r10_bev_sem: declared True but
BUILT False``. Mirroring the attach would be wrong: the R10 head refuses a training batch without R10 labels, which the frozen frames do not carry. So the harness
treats them exactly like E1-REC3's aux heads: strip from the build argv, stamp ``r10_heads_not_certified``, and the gate's judge (``box_r10_stamp_reasons``)
demands the stamp EQUAL the argv's R10 switch set.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import g_box_overfit as G  # noqa: E402
import launch_gate as LG  # noqa: E402

R10_ARGV = ["--w-box3d", "1.0", "--grad-share-terms", "tac_v6,map_hires", "--grad-share-at", "18700,24950",
            "--r10-bev-sem", "--w-r10-bev-sem", "59.3", "--r10-bev-labels", "/x/l.npz", "--r10-bev-labels-md5", "abc",
            "--r10-bev-share-target", "0.10", "--r10-bev-share-every", "500", "--r10-bev-share-group", "trunk", "--r10-bev-w-bounds", "49.4,69.2",
            "--online-pdm-scorer", "--seed", "3"]
BASE = ["--w-box3d", "1.0", "--grad-share-terms", "tac_v6,map_hires", "--grad-share-at", "18700,24950", "--online-pdm-scorer", "--seed", "3"]


def test_strip_removes_exactly_the_family_and_keeps_order():
    out, present = G.strip_r10(R10_ARGV)
    assert out == BASE and present == ["--r10-bev-sem"]
    argv = ["--a", "1", "--r10-wps", "--w-r10-wps=2.0", "--r10-wps-labels", "p", "--r10-wps-labels-md5=m", "--b"]
    assert G.strip_r10(argv) == (["--a", "1", "--b"], ["--r10-wps"])
    both, pres = G.strip_r10(R10_ARGV + ["--r10-wps", "--w-r10-wps", "1"])
    assert pres == ["--r10-bev-sem", "--r10-wps"] and both == BASE


def test_scorer_and_gradshare_never_stripped():
    out, present = G.strip_r10(BASE)
    assert out == BASE and present == []
    assert "--online-pdm-scorer" in G.strip_r10(R10_ARGV)[0]


def test_no_r10_flag_is_byte_identical():
    assert G.b3_record_fields(BASE) == {}
    build, rec = G.harness_build_argv(BASE + ["--trunk-compile"])
    assert build == BASE and set(rec) == {"trunk_compile", "trunk_compile_in_launch_argv", "trunk_compile_why"}
    h = {"other_args": {}, "audit_inputs": {}, "roots": {}}
    blk = G.identity_block(BASE, h)
    assert blk["stamps"] == {G.AUX_STAMP: [], G.T1_STAMP: []} and G.R10_STAMP not in blk["stamps"]


def test_r10_argv_record_and_identity():
    f = G.b3_record_fields(R10_ARGV)
    assert f[G.R10_STAMP] == ["--r10-bev-sem"] and f[G.R10_STAMP_WHY].strip()
    build, rec = G.harness_build_argv(R10_ARGV)
    assert build == BASE and rec["r10_flags_not_built"] == ["--r10-bev-sem"]
    h = {"other_args": {}, "audit_inputs": {}, "roots": {}}
    blk = G.identity_block(R10_ARGV, h)
    assert blk["stamps"][G.R10_STAMP] == ["--r10-bev-sem"]
    assert blk["identity_sha256"] == G.identity_block(BASE, h)["identity_sha256"]   # the certified build IS the stripped one


def test_pin_switch_set_equals_gate():
    assert tuple(G.R10_FLAGS) == tuple(LG.E1_R10_TRAINONLY_FLAGS)
    assert G.R10_STAMP == LG.E1_R10_STAMP and G.R10_STAMP_WHY == LG.E1_R10_STAMP_WHY
    assert "--online-pdm-scorer" not in LG.E1_R10_TRAINONLY_FLAGS


def _rec(stamp, why="because"):
    r = {}
    if stamp is not None:
        r[LG.E1_R10_STAMP] = stamp
    if why is not None:
        r[LG.E1_R10_STAMP_WHY] = why
    return r


def test_judge_pass_and_deliberate_regressions():
    j = LG.box_r10_stamp_reasons
    assert j("t", _rec(["--r10-bev-sem"]), R10_ARGV)[0] == []                       # correct stamp PASSES
    assert j("t", _rec(None, None), BASE)[0] == []                                  # no stamp, no switch PASSES
    assert j("t", _rec(None, None), R10_ARGV)[0]                                    # missing stamp FAILS
    assert j("t", _rec(["--r10-bev-sem", "--r10-wps"]), R10_ARGV)[0]               # extra FAILS
    assert j("t", _rec(["--r10-bev-sem", "--r10-bev-sem"]), R10_ARGV)[0]           # duplicated FAILS
    assert j("t", _rec(["--r10-bev-sem"]), BASE)[0]                                 # stamp offered to an argv without R10 FAILS
    assert j("t", _rec(["--r10-bev-sem"], None), R10_ARGV)[0]                       # no why FAILS
    assert j("t", _rec(["--r10-bev-sem"], "  "), R10_ARGV)[0]
    assert j("t", _rec("--r10-bev-sem"), R10_ARGV)[0]                               # not a list FAILS
    assert j("t", _rec(["--r10-bev-sem"]), R10_ARGV + ["--r10-wps"])[0]   # covers only one of two


def test_judge_wired_at_both_box_sites():
    for fn in (LG.judge_box_overfit, LG.judge_box_own_record):
        assert "box_r10_stamp_reasons(tag, rec, argv)" in inspect.getsource(fn)


# ---- R10-WPS box fix (MM 2026-12-10): the P4 dose flags go with their heads -------------------------------------------------------------------------
DOSE = ["--r10-dose-terms", "r10_wps", "--r10-dose-band", "0.05,0.15", "--r10-dose-damping", "0.5", "--r10-dose-w-hi", "109.0", "--r10-dose-every", "500"]
WPS = ["--r10-wps", "--w-r10-wps", "93.4", "--r10-wps-labels", "/x/w.npz", "--r10-wps-labels-md5", "abc"]


def test_dose_flags_stripped_with_wps_head():
    argv = ["--w-box3d", "1.0"] + WPS + DOSE + ["--seed", "3"]
    out, present = G.strip_r10(argv)
    assert out == ["--w-box3d", "1.0", "--seed", "3"] and present == ["--r10-wps"]
    assert not [t for t in out if t.startswith("--r10-dose")] and not {"r10_wps", "0.05,0.15", "109.0", "500", "0.5"} & set(out)


def test_dose_flags_equals_form_stripped():
    argv = ["--a", "1"] + WPS + ["--r10-dose-terms=r10_wps", "--r10-dose-band=0.05,0.15", "--r10-dose-damping=0.5", "--r10-dose-w-hi=109.0",
                                 "--r10-dose-every=500", "--b"]
    assert G.strip_r10(argv) == (["--a", "1", "--b"], ["--r10-wps"])


def test_dose_without_r10_switch_untouched():
    argv = ["--w-box3d", "1.0"] + ["--r10-dose-terms", "traj", "--r10-dose-band", "0.05,0.15"] + ["--seed", "3"]
    assert G.strip_r10(argv) == (argv, [])
    argv2 = argv + WPS                                                # a switch stripped, but the dose names only a term that stays built
    out, present = G.strip_r10(argv2)
    assert present == ["--r10-wps"] and out == argv


def test_mixed_dose_refused():
    import pytest
    with pytest.raises(SystemExit, match="mixed dose"):
        G.strip_r10(WPS + ["--r10-dose-terms", "traj,r10_wps", "--r10-dose-band", "0.05,0.15"])
    with pytest.raises(SystemExit, match="mixed dose"):
        G.strip_r10(WPS + ["--r10-dose-terms=r10_wps,traj"])


def test_real_wps_argv_through_harness_build():
    import json
    p = STACK / "ops" / "runs.d" / "nt-r10wps-s0.argv.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    argv = obj["argv"] if isinstance(obj, dict) else obj
    assert "--r10-dose-terms" in argv and "--r10-wps" in argv         # the fixture is the real WPS argv
    build, rec = G.harness_build_argv(argv)
    assert not [t for t in build if str(t).startswith("--r10-dose")] and "r10_wps" not in build and "--r10-wps" not in build
    assert rec["r10_flags_not_built"] == ["--r10-wps"]


def test_dose_constants_pinned_to_gate():
    assert tuple(G.R10_DOSE_FLAGS) == tuple(LG._R10D_FLAGS)
    assert G.R10_DOSE_TERMS_FLAG == LG._R10D_TERMS
    assert dict(G.R10_DOSE_ENABLE) == dict(LG._R10D_ENABLE)
