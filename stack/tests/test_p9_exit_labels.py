"""P9-EXIT label rule R-EXIT-1 (PREREG_P9_EXIT.md): behaviour tests + four MUTATION ARMS that must each go RED.

The pattern: ``rule_failures(mod)`` runs every behavioural check against the module's current switches and returns the
list of failed checks.  The real test asserts it is empty; each mutation arm flips ONE switch and asserts the list is
NON-empty (an arm that stays green means the check could not see that defect).
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
P9 = REPO / "TanitAD Research Lab" / "Architecture & Inference" / "Research" / "2026-12-04-refcv10-plan" / "p9_exit"
# MM 2026-12-06: a stack-only tree (the G-SUITE Thor / dev-box exports) cannot hold the package; skip ONLY then (the loads stay lazy)
pytestmark = pytest.mark.skipif(not P9.is_dir(), reason="P9 EXIT labels: research package outside stack/ is not in this tree: G-SUITE ships stack + taniteval only; the package's own tests run in a full checkout")
BL, BR = 1 << 14, 1 << 15


def _load():
    spec = importlib.util.spec_from_file_location("p9_exit_build_under_test", P9 / "build_exit_nav_labels.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def mod():
    return _load()          # a fresh module per test: switches never leak between arms


def _row(y=0, w=0, tok=0, th=0.0):
    return dict(goal_y=y, goal_w=w, nav_token=tok, nav_token_ttime=tok, theta=th)


def _run(m, rows):
    a = {k: np.array([r[k] for r in rows], dtype=np.float64 if k in ("theta", "nav_token", "nav_token_ttime") else np.int64)
         for k in rows[0]}
    return m.derive(a["goal_y"], a["goal_w"], a["nav_token"], a["nav_token_ttime"], a["theta"], BL, BR)


def _tiny_base(tmp_path, md5_ok=True):
    """A minimal base release (npz + manifest) with every column build() reads."""
    n = 6
    p = tmp_path / "base.npz"
    np.savez(p, row__goal_y=np.array([BR, BR, 0, BL, BR, BR], np.uint32), row__goal_w=np.array([BR, BR, BR, BL, BR, 0], np.uint32),
             row__nav_token=np.array([0, 2, 0, 1, 0, 0], np.float64), row__nav_token_ttime=np.array([0, 2, 0, 1, 0, 0], np.float64),
             row__rc_A50_psi=np.array([-30, -5, -40, 30, np.nan, -40], np.float64), row__rc_A50_valid=np.ones(n),
             row__v_now_ms=np.full(n, 10.0), row__k=np.arange(n, dtype=np.int16), clip__n_rows=np.array([3, 3]))
    h = hashlib.md5(open(p, "rb").read()).hexdigest()
    vocab = ["f"] * 22
    vocab[14], vocab[15] = "TAKE_EXIT_L", "TAKE_EXIT_R"
    man = {"npz_md5": h if md5_ok else "0" * 32, "vocab": {"goal22": vocab}}
    (tmp_path / "base.manifest.json").write_text(json.dumps(man))
    return str(p)


def rule_failures(m, tmp_path):
    f = []
    # exactly one decisive property per line
    r = _run(m, [_row(BR, BR, 0, -15.0)]);   f += [] if r["nav_exit_token"][0] == 4 else ["R at -15.0 must be EXIT_R (inclusive)"]
    r = _run(m, [_row(BR, BR, 0, -14.99)]);  f += [] if (r["nav_exit_token"][0] == 0 and r["nav_exit_loss_w"][0] == 0 and r["exit_state"][0] == 2) else ["R at -14.99 must disagree, w=0, token kept"]
    r = _run(m, [_row(BL, BL, 0, 15.0)]);    f += [] if r["nav_exit_token"][0] == 3 else ["L at +15 must be EXIT_L"]
    r = _run(m, [_row(BR, BR, 0, +40.0)]);   f += [] if (r["nav_exit_token"][0] == 0 and r["nav_exit_loss_w"][0] == 0) else ["CoT R but path left must disagree"]
    r = _run(m, [_row(BR, BR, 0, np.nan)]);  f += [] if (r["exit_state"][0] == 3 and r["nav_exit_loss_w"][0] == 0) else ["NaN theta must be undetermined, w=0"]
    r = _run(m, [_row(0, BR, 0, -40.0)]);    f += [] if (r["nav_exit_token"][0] == 0 and r["nav_exit_loss_w"][0] == 1 and r["exit_state"][0] == 0) else ["no CoT y bit: row untouched even with a big angle"]
    r = _run(m, [_row(0, 0, 2, -40.0)]);     f += [] if (r["nav_exit_token"][0] == 2 and r["exit_state"][0] == 0) else ["no CoT at all: untouched"]
    r = _run(m, [_row(BR, BR, 2, -40.0)]);   f += [] if (r["nav_exit_token"][0] == 4 and r["nav_exit_token_ttime"][0] == 4) else ["EXIT must win over TURN (both token columns)"]
    r = _run(m, [_row(BR | BL, BR | BL, 0, -40.0)]); f += [] if (r["exit_state"][0] == 4 and r["nav_exit_loss_w"][0] == 0 and r["nav_exit_token"][0] == 0) else ["both sides set is a conflict, w=0"]
    # md5 guard: a base whose manifest md5 is wrong must be refused
    bad = tmp_path / "bad"
    bad.mkdir()
    base = _tiny_base(bad, md5_ok=False)
    try:
        m.build("eval139", str(tmp_path / "o1"), base_path=base)
        f.append("a wrong base md5 must raise")
    except RuntimeError:
        pass
    return f


def test_rule_checks_green(mod, tmp_path):
    assert rule_failures(mod, tmp_path) == []


def test_mutation_angle_threshold_ignored_goes_red(mod, tmp_path):
    mod.ANGLE_MIN_DEG = 0.0
    assert rule_failures(mod, tmp_path) != []


def test_mutation_cot_gate_removed_goes_red(mod, tmp_path):
    mod.REQUIRE_COT = False
    assert rule_failures(mod, tmp_path) != []


def test_mutation_precedence_flipped_goes_red(mod, tmp_path):
    mod.EXIT_WINS_OVER_TURN = False
    assert rule_failures(mod, tmp_path) != []


def test_mutation_md5_check_off_goes_red(mod, tmp_path):
    mod.VERIFY_MD5 = False
    assert rule_failures(mod, tmp_path) != []


def test_build_on_tiny_base_is_correct_and_reproducible(mod, tmp_path):
    base = _tiny_base(tmp_path)
    a = mod.build("eval139", str(tmp_path / "o1"), base_path=base)
    b = mod.build("eval139", str(tmp_path / "o2"), base_path=base)
    za, zb = np.load(tmp_path / "o1" / "exit_nav_patch_eval139.npz"), np.load(tmp_path / "o2" / "exit_nav_patch_eval139.npz")
    for k in ("nav_exit_token", "nav_exit_token_ttime", "nav_exit_loss_w", "exit_state", "exit_side"):
        assert np.array_equal(za[k], zb[k])
    # rows: 0 R/-30 agree; 1 R/-5 disagree; 2 no y; 3 L/+30 agree; 4 NaN undet; 5 y without w -> untouched
    assert list(za["nav_exit_token"]) == [4, 2, 0, 3, 0, 0]
    assert list(za["nav_exit_loss_w"]) == [1, 0, 1, 1, 0, 1]
    assert list(za["exit_state"]) == [1, 2, 0, 1, 3, 0]
    c = a["counts"]
    assert c["B1_nonexit_rows_identical"] and c["B4_exit_token_without_cot_rows"] == 0
    assert c["B5_exit_token_wrong_side_or_subthreshold_rows"] == 0


def test_prereg_seal_verifies_and_tamper_is_refused(mod, tmp_path):
    assert mod.verify_seal(str(P9 / "PREREG_P9_EXIT.md"))
    raw = (P9 / "PREREG_P9_EXIT.md").read_bytes().replace(b"15.0", b"16.0", 1)
    t = tmp_path / "p.md"
    t.write_bytes(raw)
    with pytest.raises(RuntimeError):
        mod.verify_seal(str(t))


@pytest.mark.skipif(not os.path.exists("E:/refcv8_eval_kit/data/refcv8_v9labels/release/v9_labels_eval139.npz"),
                    reason="v9 eval139 release not on this machine")
def test_eval139_release_patch_invariants(mod, tmp_path):
    r = mod.build("eval139", str(tmp_path))
    c = r["counts"]
    assert c["cot_rows_R"] == 237 and c["cot_rows_L"] == 0           # base facts from exit_corpus_counts.json
    assert c["B1_nonexit_rows_identical"] and c["outside_changed_rows"] == 0
    assert c["B4_exit_token_without_cot_rows"] == 0 and c["B5_exit_token_wrong_side_or_subthreshold_rows"] == 0
    assert c["rows_token_differs_from_base"] == c["agree_rows_L"] + c["agree_rows_R"]
