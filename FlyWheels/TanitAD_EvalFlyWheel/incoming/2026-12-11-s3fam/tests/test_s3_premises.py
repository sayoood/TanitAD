#!/usr/bin/env python3
"""Tests for s3_premises.py (WP9): the S3 premises recorded beside the UNEDITED bridge. CPU, stdlib + numpy; whole file.

    python -m pytest -q -p no:cacheprovider FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-s3fam/tests/test_s3_premises.py

Each premise has a control that must pass and a RED arm that must be named:
  * the bridge pins: a git blob-id vector, an unedited tree passes, one changed byte / a missing file / a swapped file is refused (the real bridge is checked when `S3_BRIDGE_DIR` points at it; the repo
    does not carry it in every export);
  * the run record of an H and an F checkpoint passes; each missing L8 flag, a drifted value, `--uplink-grad off`, the wrong arm, R10-H carrying the table, a wrong / missing table md5, a built feed that
    disagrees with the argv, a TGP that is not the 4.0 s slot-5 head, L8-C that opens the operative edge, a wrong stop step and a wrong read step are each refused BY NAME;
  * the literals equal the launch gate's `R10S3_*` and the trainer's own stamps (so the premises, the gate and the trainer cannot drift apart);
  * the seam check: `tgp_xy` (and its alias) is found, `tgp_valid` is shape-checked, an old seam reads UNAVAILABLE with the field names it looked for.
MM questions
------------
MM answers (MM 4a3d05, 2026-12-11, at the WP9 review)
  Q-WP9-5  Correct: WP10 builds the table on Thor, then the MM writes its md5 here AND into `launch_gate._R10S3_HIER_CONST_MD5` in one land.
  Q-WP9-6  Accepted: a bridge re-pin moves these vectors in the same commit.
Q-WP9-5  `CONST_TABLE_MD5` is None (open item R10S3-HIER-CONST) -- until the MM writes the md5 here AND into `launch_gate._R10S3_HIER_CONST_MD5`, an R10-F read checks the record's md5 against its own argv only.
Q-WP9-6  The bridge pins cover `refcv8_bridge.py`, `run_bridge8.py` and `boot8.py` at tip f89b1b75. If the MM re-pins the bridge for another reason, the pins here are the ones to move (this file carries the vectors).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
ROOT = HERE.parents[4]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(ROOT / "stack" / "scripts"))
sys.path.insert(0, str(ROOT / "stack"))
import s3_premises as P  # noqa: E402

TABLE_MD5 = "a" * 32


def argv(arm: str) -> list[str]:
    a = ["--refcv8", "--no-strategic", "--r10-tgp", "--w-r10-tgp", "0.5", "--r10-tgp-t", "4.0", "--r10-tgp-tf", "1.0,0.5", "--r10-tgp-drop", "0.1", "--r10-man-tf", "0.5,0.25",
         "--r10-strategic-tac", "--w-r10-str", "0.1", "--r10-hier-feed", "live" if arm == "h" else "const", "--uplink-grad", "on", "--stop-at-step", "21837"]
    if arm == "f":
        a += ["--r10-hier-const", "/home/nvidia/x/r10_hier_const.json", "--r10-hier-const-md5", TABLE_MD5]
    return a


def config(arm: str) -> dict:
    return {"argv": argv(arm),
            "r10_l8": {"tgp": {"built": True, "t_g": 4.0, "slot": 5}, "hier": {"feed": "live" if arm == "h" else "const", "table_md5": None if arm == "h" else TABLE_MD5},
                       "str": {"bypass_ctx": True, "bypass_tac": False}},
            "uplink_grad": {"declared": "on", "built": True}, "r10_s3_run": {"reseed": None, "stop_at_step": 21837, "steps": 24956}}


def drop(cfg: dict, flag: str, n: int = 1) -> dict:
    c = copy.deepcopy(cfg)
    a = c["argv"]
    i = a.index(flag)
    del a[i:i + 1 + n]
    return c


# -------------------------------------------------------------------------------------------------------------------------- bridge pins
def test_git_blob_id_matches_git_hash_object_vectors():
    assert P.git_blob_id(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert P.git_blob_id(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def _fake_bridge(d: Path, data: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for name, b in data.items():
        (d / name).write_bytes(b)


def test_check_bridge_pass_and_each_red(tmp_path, monkeypatch):
    blobs = {n: (f"# stand-in {n}\n").encode() for n in P.BRIDGE_PINS}
    pins = {n: {"git_blob": P.git_blob_id(b), "sha256": hashlib.sha256(b).hexdigest()} for n, b in blobs.items()}
    monkeypatch.setattr(P, "BRIDGE_PINS", pins)
    ok = tmp_path / "ok"
    _fake_bridge(ok, blobs)
    r, rec = P.check_bridge(ok)
    assert r == [] and all(v["match"] for v in rec.values())
    bad = tmp_path / "edited"
    _fake_bridge(bad, dict(blobs, **{"refcv8_bridge.py": blobs["refcv8_bridge.py"] + b"# one more line\n"}))
    r, _ = P.check_bridge(bad)
    assert len(r) == 1 and "refcv8_bridge.py" in r[0] and "edited" in r[0]
    missing = tmp_path / "missing"
    _fake_bridge(missing, {k: v for k, v in blobs.items() if k != "boot8.py"})
    r, _ = P.check_bridge(missing)
    assert len(r) == 1 and "boot8.py" in r[0]
    swapped = tmp_path / "swapped"
    _fake_bridge(swapped, dict(blobs, **{"run_bridge8.py": blobs["boot8.py"]}))
    assert any("run_bridge8.py" in x for x in P.check_bridge(swapped)[0])


@pytest.mark.skipif(not os.environ.get("S3_BRIDGE_DIR"), reason="S3_BRIDGE_DIR = a directory holding the UNEDITED bridge files at the tip")
def test_the_real_bridge_is_the_pinned_one():
    r, rec = P.check_bridge(os.environ["S3_BRIDGE_DIR"])
    assert r == [], (r, rec)


# -------------------------------------------------------------------------------------------------------------------------- the run record
@pytest.mark.parametrize("arm", ["h", "f"])
def test_the_run_record_of_each_arm_meets_the_premises(arm):
    r, rec = P.check_run_record(config(arm), arm, const_md5=TABLE_MD5 if arm == "f" else None, read_step=21837)
    assert r == [] and rec["feed"] == ("live" if arm == "h" else "const") and rec["bridge_premises_kept"] == {"strategic_off": True, "r8_enabled": True}
    assert P.check_run_record(config(arm), None, const_md5=None)[0] == []                       # an unnamed arm: either is accepted


@pytest.mark.parametrize("arm", ["h", "f"])
@pytest.mark.parametrize("flag,n", [("--refcv8", 0), ("--no-strategic", 0), ("--r10-tgp", 0), ("--r10-tgp-t", 1), ("--r10-man-tf", 1), ("--r10-strategic-tac", 0), ("--r10-hier-feed", 1),
                                    ("--uplink-grad", 1), ("--stop-at-step", 1)])
def test_RED_a_missing_L8_flag_is_named(arm, flag, n):
    r, _ = P.check_run_record(drop(config(arm), flag, n), arm)
    assert any(flag in x for x in r), (flag, r)


@pytest.mark.parametrize("flag,bad", [("--r10-tgp-t", "6.0"), ("--uplink-grad", "off"), ("--r10-hier-feed", "maybe"), ("--stop-at-step", "24956")])
def test_RED_a_drifted_value_is_named(flag, bad):
    c = config("h")
    c["argv"][c["argv"].index(flag) + 1] = bad
    r, _ = P.check_run_record(c, None)
    assert any(flag in x for x in r), (flag, r)


def test_RED_the_wrong_arm_and_the_const_table_premises():
    assert any("asked for R10-F" in x for x in P.check_run_record(config("h"), "f")[0])
    assert any("asked for R10-H" in x for x in P.check_run_record(config("f"), "h")[0])
    c = config("h")
    c["argv"] += ["--r10-hier-const", "/x/r10_hier_const.json"]
    assert any("R10-H (live) carries the const table" in x for x in P.check_run_record(c, "h")[0])
    c = config("f")
    c["r10_l8"]["hier"]["table_md5"] = "b" * 32
    assert any("built table md5" in x for x in P.check_run_record(c, "f", const_md5=TABLE_MD5)[0])
    assert any("not the sealed" in x for x in P.check_run_record(config("f"), "f", const_md5="c" * 32)[0])
    c = config("f")
    c["argv"][c["argv"].index("--r10-hier-const-md5") + 1] = "nothex"
    assert any("not a 32-digit md5" in x for x in P.check_run_record(c, "f")[0])
    assert P.check_run_record(config("f"), "f", const_md5=None)[0] == []            # the pin is open: only the record's own agreement is read


def test_RED_the_built_stamps_must_agree_with_the_argv():
    c = config("h")
    c["r10_l8"]["hier"]["feed"] = "const"
    assert any("BUILT feed" in x for x in P.check_run_record(c, "h")[0])
    c = config("h")
    c["r10_l8"]["tgp"]["t_g"] = 2.0
    assert any("4.0 s slot-5" in x for x in P.check_run_record(c, "h")[0])
    c = config("h")
    c["r10_l8"]["str"]["bypass_ctx"] = False                                          # the operative edge re-opened: the bridge's strategic_off premise would be false
    assert any("ONLY the strategic -> tactical edge" in x for x in P.check_run_record(c, "h")[0])
    c = config("h")
    c["uplink_grad"] = {"declared": "on", "built": False}
    assert any("uplink_grad" in x for x in P.check_run_record(c, "h")[0])
    c = config("h")
    c.pop("uplink_grad")
    assert any("uplink_grad" in x for x in P.check_run_record(c, "h")[0])
    c = config("h")
    c.pop("r10_l8")
    assert any("no `r10_l8` block" in x for x in P.check_run_record(c, "h")[0])
    assert any("no `argv`" in x for x in P.check_run_record({}, None)[0])
    assert any("EMA at step 21837" in x for x in P.check_run_record(config("h"), "h", read_step=12478)[0])


def test_an_old_A1_style_record_is_refused_not_misread():
    old = {"argv": ["--refcv8", "--no-strategic", "--r8-no-rc"], "uplink_grad": None}
    r, _ = P.check_run_record(old, None)
    assert len(r) >= 8, r


# -------------------------------------------------------------------------------------------------------------------------- the literals equal the gate's and the trainer's
def test_the_literals_equal_the_launch_gates_and_the_trainers():
    import launch_gate as LG
    assert P.READ_STEP == int(LG.R10S3_L8_VALUES["--stop-at-step"]) == 21837
    assert P.L8_ARGV["--r10-tgp-t"] == LG.R10S3_L8_VALUES["--r10-tgp-t"] and P.L8_ARGV["--uplink-grad"] == LG.R10S3_L8_VALUES["--uplink-grad"]
    assert set(P.L8_ARGV["--r10-hier-feed"]) == set(LG.R10S3_ARMS.values())
    assert set(P.L8_ARGV) - {"--refcv8", "--no-strategic"} <= set(LG.R10S3_L8_FLAGS) | set(LG.R10S3_L8_VALUES)
    assert P.CONST_TABLE_MD5 == LG._R10S3_HIER_CONST_MD5                              # both open together (None) or both the SAME md5 (R10S3-HIER-CONST, written in one land by close_s3_pins.py)
    assert P.CONST_TABLE_MD5 is None or re.fullmatch(r"[0-9a-f]{32}", P.CONST_TABLE_MD5)
    from tanitad.refs import refcv10_hier as H, refcv10_tgp as G
    assert P.CONST_TABLE["schema"] == H.SCHEMA
    assert abs(P.TGP_SEAM["t_g_s"] - 4.0) < 1e-12 and P.TGP_SEAM["plan_slot"] == G.slot_for(4.0)
    assert P.TGP_SEAM["alias"] == "r10_tgp_mu"                                           # the model output key the loss reads (`out["r10_tgp_mu"]`)
    for name in ("refcv8_bridge.py", "run_bridge8.py", "boot8.py"):
        assert set(P.BRIDGE_PINS[name]) == {"git_blob", "sha256"} and len(P.BRIDGE_PINS[name]["git_blob"]) == 40 and len(P.BRIDGE_PINS[name]["sha256"]) == 64


def test_the_premises_check_the_real_stamps_the_trainer_writes():
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "stack" / "tests"))
    import test_r10_l8_wiring as W
    from tanitad.refs import refcv10_hier as H, refcv10_str as S, refcv10_tgp as G
    T = W.trainer()
    cfg, m0 = W.build(T, 0)
    st = {k: v.clone() for k, v in m0.state_dict().items()}
    import tempfile
    tab = W.table_file(tempfile.mkdtemp(dir=os.environ.get("TMP")))
    for arm, mode in (("h", "live"), ("f", "const")):
        args = W.l8_args(mode, tab)
        _, m, _ = W.l8_model(T, st, args)
        c = {"argv": argv(arm), "r10_l8": {"tgp": G.stamp(m, args), "hier": H.stamp(m, args), "str": S.stamp(m, args)}, "uplink_grad": {"declared": "on", "built": bool(m.cfg.uplink_grad)}}
        if arm == "f":
            c["argv"][c["argv"].index("--r10-hier-const-md5") + 1] = tab[1]
        r, rec = P.check_run_record(c, arm, const_md5=tab[1] if arm == "f" else None, read_step=21837)
        assert r == [], (arm, r)
        assert rec["feed"] == mode


# -------------------------------------------------------------------------------------------------------------------------- the seam
def test_the_seam_check_finds_the_field_and_names_what_it_looked_for():
    ok = {"tgp_xy": np.zeros((5, 2)), "tgp_valid": np.ones(5, bool)}
    r, rec = P.check_seam(ok, 5)
    assert r == [] and rec["field"] == "tgp_xy"
    assert P.check_seam({"r10_tgp_mu": np.zeros((5, 3))}, 5)[0] == []                     # the alias
    r, rec = P.check_seam({"traj": np.zeros((5, 8, 2))}, 5)
    assert len(r) == 1 and "tgp_xy" in r[0] and "r10_tgp_mu" in r[0] and rec["field"] is None
    assert any("rows for" in x for x in P.check_seam(ok, 6)[0])
    assert any("not [N, >=2]" in x for x in P.check_seam({"tgp_xy": np.zeros((5,))}, 5)[0])
    assert any("tgp_valid" in x for x in P.check_seam({"tgp_xy": np.zeros((5, 2)), "tgp_valid": np.ones(4, bool)}, 5)[0])
    nf = np.zeros((5, 2))
    nf[1, 0] = np.nan
    assert any("non-finite" in x for x in P.check_seam({"tgp_xy": nf}, 5)[0])
    assert P.check_seam({"tgp_xy": nf, "tgp_valid": np.array([1, 0, 1, 1, 1], bool)}, 5)[0] == []   # a masked non-finite row is fine
    assert P.check_seam(["tgp_xy"])[0] == []                                              # a key list only: presence


# -------------------------------------------------------------------------------------------------------------------------- the CLI
def test_cli_exit_codes(tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(config("h")), encoding="utf-8")
    bad.write_text(json.dumps(drop(config("h"), "--r10-tgp")), encoding="utf-8")
    run = lambda *a: subprocess.run([sys.executable, "-I", str(CODE / "s3_premises.py"), *a], capture_output=True, text=True, encoding="utf-8", timeout=120)   # noqa: E731
    r = run("--config", str(good), "--arm", "h")
    assert r.returncode == 0 and json.loads(r.stdout)["verdict"] == "PASS", r.stdout
    r = run("--config", str(bad), "--arm", "h")
    assert r.returncode == 1 and json.loads(r.stdout)["verdict"] == "FAIL"
    assert run("--config", str(tmp_path / "nope.json")).returncode == 2
    assert run("--bogus").returncode == 2


def test_the_record_document_names_the_open_item_and_the_pins():
    d = P.premises_record()
    assert d["const_table"]["open_item"] == ("R10S3-HIER-CONST" if P.CONST_TABLE_MD5 is None else None) and d["read_step"] == 21837 and set(d["bridge_pins"]) == {"refcv8_bridge.py", "run_bridge8.py", "boot8.py"}
    json.dumps(d)


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", __file__]))
