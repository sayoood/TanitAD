"""MM 2026-12-03, PREREG_L7NS1_QRERANK.AMENDMENT-1: Q1 gates on the PRE-GRAFT form (the emitting head vs its own output conf_pre).
A Q1.json written under the sealed strict form must not satisfy the read's control, and the tools default to the amended form."""
import json
import os

import numpy as np

import l7ns1_rerank as R1
import q_identity as QI

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.dirname(HERE)


def _q1_json(form, tmp_path):
    paths = {}
    seeds = {}
    for sd in ("s0", "s1"):
        p = tmp_path / f"q_{sd}.npz"
        np.savez(p, q=np.zeros((2, 3, 4), np.float32))
        paths[sd] = str(p)
        seeds[sd] = {"file_sha256": R1.FH.sha256_file(str(p))}
    return {"pass": True, "form": form, "seeds": seeds, "Q1_strict_pass_all_seeds": form == "strict",
            "Q1_pre_graft_pass_all_seeds": True, "Q1_MUT_pass": True}, paths


def test_read_gates_on_pre_graft_only(tmp_path):
    q1, paths = _q1_json("pre_graft", tmp_path)
    assert R1.control_from_q1(q1, paths, smoke=False)["pass"]
    q1s, paths = _q1_json("strict", tmp_path)
    assert not R1.control_from_q1(q1s, paths, smoke=False)["pass"]


def test_tool_and_pod_defaults_are_the_amended_form():
    src = open(os.path.join(BUILD, "code", "q_identity.py"), encoding="utf-8").read()
    assert 'add_argument("--form", default="pre_graft"' in src
    pod = open(os.path.join(BUILD, "pod", "pod_l7ns1_q.sh"), encoding="utf-8").read()
    assert "Q1FORM=${Q1FORM:-pre_graft}" in pod
    assert "strict" in QI.__doc__        # the strict form is still computed and reported as a diagnostic
