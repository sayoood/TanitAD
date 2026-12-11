"""refcv10 P3 part 1: the launch-gate profile `p3wpi` and its argv -- A1X-C's argv + EXACTLY ONE lever (`--wp-index on`).

No new trainer flag: `--wp-index*` already has its G-DVB entries (`declared_vs_built._c_wp_index`); this file pins the profile, the argv diff
and that A1X-C's own profile is not moved. Modelled on `test_r10_wps_gate.py`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

P3_ARGV = STACK / "ops/runs.d/nt-p3wpi-s0.argv.json"
X4C_ARGV = STACK / "ops/runs.d/nt-a1x-cont-s0.argv.json"
TAU_RECORD = STACK / "tanitad/configs/refcv8_nav_compliance_tau_train4572.json"
ACK_FILE = STACK / "tanitad/configs/refcv8_nt/AMENDMENT_ACK_NT.txt"
ACK_PMAP = [("/home/nvidia/r8ns/nt/inputs", str(ACK_FILE.parent))]


@pytest.fixture(scope="module")
def LG():
    import launch_gate as _LG
    return _LG


def _argv(path) -> list:
    return list(json.loads(Path(path).read_text(encoding="utf-8"))["argv"])


def _refusals(LG, prof, argv):
    r = LG.profile_argv_rules(prof, argv, {"nav_tau_record": str(TAU_RECORD)}, ACK_PMAP)[0]
    return [x for x in r if not (("--r8-v9-md5" in x and "PENDING-NT-CORPUS" in x) or "@@FILL" in x or "FILL" in x.split(":")[0])]


def test_the_argv_is_a1xc_plus_exactly_the_lever():
    a, b = _argv(X4C_ARGV), _argv(P3_ARGV)
    ia, ib = a.index("--out"), b.index("--out")
    assert a[ia + 1].endswith("nt-a1x-cont-s0") and b[ib + 1].endswith("nt-p3wpi-s0")
    a2, b2 = list(a), list(b)
    a2[ia + 1] = b2[ib + 1] = "<out>"
    assert b2 == a2 + ["--wp-index", "on"]
    for flag in ("--seed", "--init-from", "--steps", "--lr", "--opt", "--batch", "--ema-decay", "--window-starts", "--bev-coupling", "--agents"):
        assert a[a.index(flag) + 1] == b[b.index(flag) + 1], flag


def test_profile_exists_with_one_open_item_that_keeps_a_token_from_pass(LG):
    p = LG.PROFILES["p3wpi"]
    assert p["name"] == "p3wpi" and "--wp-index" in p["required_flags"] and p["required_values"]["--wp-index"] == "on"
    assert {i["id"] for i in p["open_items"]} - {i["id"] for i in LG.PROFILES["refcv8-nt-x4c"].get("open_items", ())} == {"P3W-PREREG"}
    assert LG._P3W_PREREG_BLOB is None
    assert any("P3W-PREREG" in r for r in LG.open_item_reasons(p, _argv(P3_ARGV)))


def test_profile_accepts_exactly_the_p3_argv(LG):
    assert _refusals(LG, LG.PROFILES["p3wpi"], _argv(P3_ARGV)) == []


def test_RED_the_lever_missing_or_off_is_refused_by_name(LG):
    a = _argv(P3_ARGV)
    i = a.index("--wp-index")
    assert any("--wp-index" in x for x in _refusals(LG, LG.PROFILES["p3wpi"], a[:i] + a[i + 2:]))
    off = list(a)
    off[i + 1] = "off"
    assert any("--wp-index" in x for x in _refusals(LG, LG.PROFILES["p3wpi"], off))


@pytest.mark.parametrize("extra", [["--r10-bev-sem"], ["--online-pdm-scorer"], ["--r10-dose-terms", "tac_v6"], ["--r10-wps"], ["--r9-plan-box-tokens"]])
def test_RED_a_stacked_lever_is_refused_and_the_control_is_clean(LG, extra):
    r = _refusals(LG, LG.PROFILES["p3wpi"], _argv(P3_ARGV) + extra)
    assert any(extra[0] in x for x in r), (extra, r)
    assert not [x for x in _refusals(LG, LG.PROFILES["p3wpi"], _argv(P3_ARGV)) if extra[0] in x]


def test_RED_a1xc_argv_does_not_satisfy_p3wpi_and_x4c_is_still_clean(LG):
    assert any("--wp-index" in x for x in _refusals(LG, LG.PROFILES["p3wpi"], _argv(X4C_ARGV)))
    assert _refusals(LG, LG.PROFILES["refcv8-nt-x4c"], _argv(X4C_ARGV)) == []


def test_the_r10_profiles_are_not_moved(LG):
    for name in ("refcv8-nt-x4c", "r10wps"):
        base = LG.PROFILES[name]
        assert "--wp-index" not in base["required_flags"] and "--wp-index" not in base["required_values"]


def test_the_trainer_parses_the_p3_argv():
    import refc_v3_train as T
    a = T.build_parser().parse_args(_argv(P3_ARGV))
    assert a.wp_index == "on" and a.agents == "head"
