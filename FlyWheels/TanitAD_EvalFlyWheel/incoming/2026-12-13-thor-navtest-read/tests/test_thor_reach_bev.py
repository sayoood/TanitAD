"""code R10-BEV reachability (thor/r10_reach_thor.py check_bev): the check the pod kit lacked. Uses the REAL refcv10_bevsem head of the export (byte-identical to launch commit 3201be5c) on a stand-in model;
each check has a RED arm. `r10_reach.py` itself is untouched: without the wrapper R10-BEV still refuses (no_lever_check_defined)."""
import copy
import inspect
import os
import subprocess
import sys

import pytest

from conftest import REPO, THOR

torch = pytest.importorskip("torch")
nn = torch.nn
if os.path.join(REPO, "stack") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "stack"))
from tanitad.refs import refcv10_bevsem as BS  # noqa: E402

import r10_reach_thor as RT  # noqa: E402
import r10_reach as RR  # noqa: E402

TREE = "C:/arm/tree"
FILE = TREE + "/stack/tanitad/__init__.py"


class _Perc(nn.Module):
    def __init__(self, head=True):
        super().__init__()
        if head:
            self.r10_bev_sem = BS.BevSemHead(96)


class _Model(nn.Module):
    def __init__(self, head=True):
        super().__init__()
        self._perception = _Perc(head)


def _cfg(m):
    n = sum(p.numel() for p in m._perception.r10_bev_sem.parameters())
    return {"r10_bev_sem": {"built": True, "n_params": n}}


def _run(model, cfg, **kw):
    kw.setdefault("tanitad_file", FILE)
    return RT.check_bev(model, cfg, TREE, **kw)


def _ok(checks):
    return {c["name"]: c["ok"] for c in checks}


def _eval(m):
    m.eval()
    return m


def test_green_the_built_head_passes_every_check():
    m = _eval(_Model())
    res = _ok(_run(m, _cfg(m)))
    assert res == {"tree_is_arm_tree": True, "config_declares": True, "heads_built": True, "eval_mode": True, "head_training_only": True}


def test_registered_in_the_pod_kits_check_table_and_the_pod_file_alone_still_refuses(tmp_path):
    assert RR.CHECKS["r10bev"] is RT.check_bev
    src = open(os.path.join(THOR, "r10_reach.py"), encoding="utf-8").read()
    assert '"r10bev"' not in src.split("CHECKS = {", 1)[1].split("}", 1)[0]
    helper = tmp_path / "pod_only.py"
    helper.write_text("import sys\nsys.path.insert(0, sys.argv[1])\nimport r10_reach as R\nprint(R.evaluate('r10bev', None, None, None))\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", str(helper), THOR], capture_output=True, text=True, encoding="utf-8")
    assert "no_lever_check_defined" in r.stdout


@pytest.mark.parametrize("what", ["wrong_tree", "no_config", "config_not_built", "no_head", "param_mismatch", "train_mode", "no_gate"])
def test_RED_each_check_fails_when_its_condition_is_broken(what):
    m = _eval(_Model())
    cfg = _cfg(m)
    kw = {}
    if what == "wrong_tree":
        kw["tanitad_file"] = "C:/other/tree/stack/tanitad/__init__.py"
        bad = "tree_is_arm_tree"
    elif what == "no_config":
        cfg = {}
        bad = "config_declares"
    elif what == "config_not_built":
        cfg["r10_bev_sem"]["built"] = False
        bad = "config_declares"
    elif what == "no_head":
        m = _eval(_Model(head=False))
        bad = "heads_built"
    elif what == "param_mismatch":
        cfg["r10_bev_sem"]["n_params"] += 1
        bad = "heads_built"
    elif what == "train_mode":
        m.train()
        bad = "eval_mode"
    else:
        kw["module_src"] = inspect.getsource(BS).replace("not model.training", "True")
        bad = "head_training_only"
    res = _ok(_run(m, cfg, **kw))
    assert res[bad] is False, res
    assert sum(1 for v in res.values() if not v) >= 1


def test_the_override_check_is_the_pod_kits_own():
    m = _eval(_Model())
    good = {"remapped": {"--agent-join": {"source": "recorded override"}, "--join3d": {"source": "recorded override"}}, "overrides_file": "/b/refcv8_eval_remap_devbox.json"}
    res = _ok(_run(m, _cfg(m), argv_remap=good, battery_code="/b"))
    assert res["eval_override_used"] is True
    bad = copy.deepcopy(good)
    bad["remapped"]["--join3d"]["source"] = "default"
    assert _ok(_run(m, _cfg(m), argv_remap=bad, battery_code="/b"))["eval_override_used"] is False


def test_the_wrapper_runs_under_isolated_mode_as_the_runner_calls_it():
    r = subprocess.run([sys.executable, "-I", os.path.join(THOR, "r10_reach_thor.py")], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 2 and "--arm" in r.stderr
