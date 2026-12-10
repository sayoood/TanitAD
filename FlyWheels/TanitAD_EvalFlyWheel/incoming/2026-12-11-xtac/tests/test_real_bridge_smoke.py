"""5-token CPU smoke through the REAL ``run_bridge8.main`` (``_smoke_driver.py``: stand-in checkpoint / bank / lift, everything else the banked code).  Run the WHOLE file.

Skipped (with the reason) when the NavSim kits the banked bridge imports are not under the tree (``XTAC_TREE`` or the repo root).  Proves on the real call path:
the patched attributes ARE what ``run_bridge8`` calls (every arm forwards 10 = 2 seeds x 5 tokens through the probe), OWN reproduces the plain unwrapped bridge bit for bit
(rows' knots / poses and the seam), SELF == OWN, K-CUT / K-SHUF / O-ALL run to rc 0 with every edit counted, and a probe whose edit cannot be reached exits non-zero."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import conftest as CF
import _tiny as TN
import tac_probe as TP

INC = "FlyWheels/TanitAD_EvalFlyWheel/incoming"
NEED = [f"{INC}/2026-10-19-refcv8-navsim/code/refcv8_bridge.py", f"{INC}/2026-09-28-refcv7-standard-tests/navsim/code/refcv7_bridge.py",
        f"{INC}/2026-09-23-refcv6-standard-tests/navsim/code/frames416.py", f"{INC}/2026-09-19-navsim-refcv4b-bridge/code/build_frames.py",
        f"{INC}/2026-10-15-refcv8-milestone-battery/code/r8_repoint.py", f"{INC}/2026-09-28-refcv7-standard-tests/battery/code/microbatch.py"]
missing = [p for p in NEED if not os.path.exists(os.path.join(CF.ROOT, p))]
pytestmark = pytest.mark.skipif(bool(missing), reason=f"banked bridge dependencies absent under {CF.ROOT}: {missing[:2]}")
DRIVER = os.path.join(CF.HERE, "_smoke_driver.py")
TOK = [f"smoke{i}" for i in range(5)]
LOG = [f"log{i // 2}" for i in range(5)]


def drive(out, arm, *extra, expect_rc=0):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-I", DRIVER, CF.ROOT, out, arm, *extra], capture_output=True, text=True, env=env, timeout=900, encoding="utf-8", errors="replace")
    assert p.returncode == expect_rc, (arm, p.returncode, p.stdout[-1500:], p.stderr[-2500:])
    return p


def rows(out, arm):
    return {json.loads(l)["token"]: json.loads(l) for l in open(os.path.join(out, "bridge", f"rows_{arm}.jsonl"), encoding="utf-8")}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("smoke"))
    gt = TN.write_gt(os.path.join(d, "gt.npz"), tokens=TOK, logs=LOG)
    w = {"d": d, "gt": gt}
    for arm in ("PLAIN", "OWN"):
        drive(os.path.join(d, arm), arm)
    own = os.path.join(d, "OWN", "bridge")
    tab = TP.table_from_own_dump([os.path.join(own, "tac_OWN_s0.npz"), os.path.join(own, "tac_OWN_s1.npz")])
    w["table"] = os.path.join(d, "table.json")
    json.dump(tab, open(w["table"], "w"))
    drive(os.path.join(d, "SELF"), "SELF")
    drive(os.path.join(d, "K-CUT"), "K-CUT", "--hier-const", w["table"])
    drive(os.path.join(d, "K-SHUF"), "K-SHUF", "--gt", gt, "--donor", own)
    drive(os.path.join(d, "O-ALL"), "O-ALL", "--gt", gt)
    return w


def test_own_reproduces_the_plain_unwrapped_bridge_bit_for_bit(world):
    for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
        a, b = rows(os.path.join(world["d"], "PLAIN"), arm), rows(os.path.join(world["d"], "OWN"), arm)
        assert sorted(a) == sorted(b) == sorted(TOK)
        for t in TOK:
            assert a[t]["knots"] == b[t]["knots"] and a[t]["poses"] == b[t]["poses"] and a[t]["seed"] == b[t]["seed"] and a[t]["diag"] == b[t]["diag"]
        za = np.load(os.path.join(world["d"], "PLAIN", "bridge", f"seam_{arm}.npz"))
        zb = np.load(os.path.join(world["d"], "OWN", "bridge", f"seam_{arm}.npz"))
        assert np.array_equal(za["poses"], zb["poses"]) and np.array_equal(za["token"], zb["token"])


def test_every_arm_ran_through_the_probe_on_the_real_call_path(world):
    for arm in ("OWN", "SELF", "K-CUT", "K-SHUF", "O-ALL"):
        r = json.load(open(os.path.join(world["d"], arm, "bridge", TP.RECORD_NAME), encoding="utf-8"))
        assert r["rc"] == 0 and r["counts"]["tokens"] == 10 and r["counts"]["pairing_checks"] == 10, arm
    c = lambda a: json.load(open(os.path.join(world["d"], a, "bridge", TP.RECORD_NAME), encoding="utf-8"))["counts"]  # noqa: E731
    assert c("SELF")["self_forces"] == 10
    assert c("K-CUT")["feed_edits"] == 90 and c("K-SHUF")["feed_edits"] == 100
    assert c("O-ALL")["goal_edits"] == 10 and c("O-ALL")["forced_lat3"] == 10 and c("O-ALL")["readbacks_ok"] == 30


def test_self_equals_own_on_the_real_path(world):
    for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
        a, b = rows(os.path.join(world["d"], "OWN"), arm), rows(os.path.join(world["d"], "SELF"), arm)
        assert all(a[t]["knots"] == b[t]["knots"] for t in TOK)


def test_edits_reach_the_fed_feeds_on_the_real_path(world):
    """The FED feeds (what the planner received, tapped inside the real forward) differ from OWN's under K-CUT / K-SHUF / O-ALL, and the dump of OWN equals
    itself.  Plan movement is NOT asserted here: this stand-in's random-weight selector picks candidate 19 for all 10 forwards in EVERY arm (measured), so the
    plan cannot move; plan movement under each edit is proven on the tiny build in test_tac_probe.py (O-GOAL2, K-SHUF, D-1)."""
    own = np.load(os.path.join(world["d"], "OWN", "bridge", "tac_OWN_s0.npz"))
    for arm, keys in (("K-CUT", TP.KCUT_FEEDS), ("K-SHUF", TP.FEED_NAMES), ("O-ALL", ("g_tac", "logp_lat3", "logp_lon6"))):
        z = np.load(os.path.join(world["d"], arm, "bridge", f"tac_{arm}_s0.npz"))
        assert list(z["token"]) == list(own["token"])
        for k in keys:
            assert not np.array_equal(z[k], own[k]), (arm, k)


def test_a_missing_input_for_the_arm_refuses_before_any_forward(world):
    p = subprocess.run([sys.executable, "-I", DRIVER, CF.ROOT, os.path.join(world["d"], "refuse"), "K-CUT"], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), encoding="utf-8", errors="replace")
    assert p.returncode != 0 and "needs --hier-const" in (p.stdout + p.stderr)
