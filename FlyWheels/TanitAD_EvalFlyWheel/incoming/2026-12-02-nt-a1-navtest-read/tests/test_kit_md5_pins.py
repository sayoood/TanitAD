"""The X2/X3 kit's checkpoint md5 constants must equal the BANKED build record, never a hand-typed copy.

Why (MEASURED 2026-12-02): x2x3_env.sh and RUNBOOK_X2X3.md carried THETA_DEC_MD5 = dad4cb5b4fb3..., one hex digit off the file's real md5
dad4cb5b5fb3... (md5sum on Thor AND on the pod; WISEFT_MOD2_BUILD.json outputs.DEC.md5; both banked A0 seam manifests). The preflight and
the pod K0 check would have refused A0 -- or, in a guard that only logs, would have mislabelled it.  Source of truth here is the build
record that wrote the file (readback_bitexact true), not prose.
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(HERE)
REL_BUILD = os.path.join("FlyWheels", "TanitAD_EvalFlyWheel", "incoming", "2026-10-21-refcv8-wiseft", "mod2", "result",
                         "WISEFT_MOD2_BUILD.json")


def _repo_root():
    p = KIT
    for _ in range(10):
        if os.path.exists(os.path.join(p, REL_BUILD)):
            return p
        q = os.path.dirname(p)
        if q == p:
            break
        p = q
    raise AssertionError(f"build record {REL_BUILD} not found above {KIT}")


def _build():
    with open(os.path.join(_repo_root(), REL_BUILD), encoding="utf-8") as f:
        return json.load(f)


def _env_consts():
    txt = open(os.path.join(KIT, "code", "x2x3_env.sh"), encoding="utf-8").read()
    got = dict(re.findall(r"\b(THETA_DEC_MD5|R8_EMA_MD5)=([0-9a-f]{32})\b", txt))
    assert set(got) == {"THETA_DEC_MD5", "R8_EMA_MD5"}, got
    return got


def test_env_theta_dec_md5_equals_build_record():
    b = _build()
    assert b["outputs"]["DEC"]["path"].endswith("ckpt_wiseft_mod2_DEC.pt")
    assert b["outputs"]["DEC"]["readback_bitexact"] is True
    assert _env_consts()["THETA_DEC_MD5"] == b["outputs"]["DEC"]["md5"]


def test_env_r8_ema_md5_equals_build_record_source():
    assert _env_consts()["R8_EMA_MD5"] == _build()["theta8_md5"]


def test_runbook_md5_literals_are_the_pinned_ones():
    """Every 32-hex md5 literal the runbook quotes next to A0 / refcv8 EMA-48,852 must be one of the two BUILD-RECORD values
    (pinned to the record directly, not to x2x3_env.sh, so a typo copied into both files is still caught)."""
    b = _build()
    pinned = {b["outputs"]["DEC"]["md5"], b["theta8_md5"]}
    txt = open(os.path.join(KIT, "RUNBOOK_X2X3.md"), encoding="utf-8").read()
    bad = []
    for line in txt.splitlines():
        if "DEC" in line or "theta_DEC" in line or "48852" in line or "48,852" in line:
            for h in re.findall(r"\b[0-9a-f]{32}\b", line):
                if h not in pinned:
                    bad.append((h, line.strip()[:120]))
    assert not bad, bad
