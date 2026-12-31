"""The pod chain cannot run here (no pod, no go): it is syntax-checked and its refusals / markers pinned by text."""
import os
import shutil
import subprocess

import pytest

import conftest as CF

SH = os.path.join(CF.KIT, "pod", "xtac_chain.sh")


def test_chain_script_is_syntactically_valid_bash():
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("no bash")
    p = subprocess.run([bash, "-n", SH], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_chain_refuses_without_the_go_and_names_every_arm():
    s = open(SH, encoding="utf-8").read()
    assert "GO_XTAC.txt" in s and "ZZREFUSE_no_go" in s and "--dry" in s
    for arm in ("OWN", "SELF", "K-CUT", "K-SHUF", "O-SHARP", "O-HYP", "O-GOAL2", "O-ALL"):
        assert arm in s
    assert "tac_probe.py" in s and "xtac_read.py" in s and "A1_MD5" in s
