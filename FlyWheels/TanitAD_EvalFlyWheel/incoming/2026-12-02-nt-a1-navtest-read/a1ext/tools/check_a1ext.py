"""Static checks of the A1-extension prep (a1ext). CPU only; reads the files beside it. Run:
   python -m pytest -q test_a1ext.py --basetemp <dir>      (A1EXT_GATE / A1EXT_LRSCHED override the module paths)"""
import importlib.util, json, math, os, sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
GATE = Path(os.environ.get("A1EXT_GATE", HERE / "_src" / "launch_gate_patched.py"))
LRS = Path(os.environ.get("A1EXT_LRSCHED", HERE / "_src" / "lr_schedule.py"))
A1 = HERE / "_src" / "nt-a1-s0.argv.json"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def lg():
    return _load(GATE, "lg_a1ext")


def pairs(argv):
    out, i = {}, 0
    while i < len(argv):
        j = i + 1
        while j < len(argv) and not (argv[j].startswith("--") and len(argv[j]) > 2 and not argv[j][2].isdigit()):
            j += 1
        assert argv[i] not in out
        out[argv[i]] = " ".join(argv[i + 1:j])
        i = j
    return out


def rec(name):
    return json.loads((HERE / f"{name}.argv.json").read_text(encoding="utf-8"))


def test_base_profile_untouched(lg):
    assert lg.PROFILES["refcv8-nt"]["required_values"]["--steps"] == "12478"


@pytest.mark.parametrize("k", ["x4c", "x4f"])
def test_profile_differs_in_exactly_three_literals(lg, k):
    b, e = lg.PROFILES["refcv8-nt"]["required_values"], lg.PROFILES["refcv8-nt-" + k]["required_values"]
    assert {f for f in set(b) | set(e) if b.get(f) != e.get(f)} == {"--steps", "--snapshot-steps", "--grad-share-at"}
    assert e["--steps"] == "24956"


@pytest.mark.parametrize("k", ["x4c", "x4f"])
def test_open_item_blocks_until_pi(lg, k):
    assert "NT-X4-AMENDMENT" in [it["id"] for it in lg.PROFILES["refcv8-nt-" + k]["open_items"]]


@pytest.mark.parametrize("k,name", [("x4c", "a1ext_continue"), ("x4f", "a1ext_fresh")])
def test_argv_meets_profile_literals_and_differs_from_a1_in_four_flags(lg, k, name):
    r = rec(name)
    got, a1 = pairs(r["argv"]), pairs(json.loads(A1.read_text(encoding="utf-8"))["argv"])
    assert set(got) == set(a1)
    assert {f for f in got if got[f] != a1[f]} == {"--steps", "--out", "--snapshot-steps", "--grad-share-at"}
    for f, v in lg.PROFILES["refcv8-nt-" + k]["required_values"].items():
        vv = " ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)
        assert got.get(f) == vv, (f, got.get(f), v)
    assert lg.argv_sha256(r["argv"]) == r["gate_argv_sha256"]


@pytest.mark.parametrize("name", ["a1ext_continue", "a1ext_fresh"])
def test_snapshots_and_readings_inside_run(name):
    g = pairs(rec(name)["argv"])
    for f in ("--snapshot-steps", "--grad-share-at"):
        v = [int(x) for x in g[f].split(",")]
        assert len(set(v)) == len(v) and all(0 <= s <= 24956 for s in v)
    assert all(int(x) % 50 == 0 for x in g["--grad-share-at"].split(","))   # multiples of --grad-share-every / --log-every


def test_continue_schedule_is_a_warm_restart_not_a_continuation():
    m = _load(LRS, "lrs_a1ext")
    assert m.cosine_factor(12477, 1000, 12478) < 1e-7                       # A1's last update: LR ~ 0
    f = m.cosine_factor(12478, 1000, 24956)                                 # the --steps 24956 resume: first update
    assert 0.53 < f < 0.54
    assert m.cosine_factor(24955, 1000, 24956) < 1e-7
    tf = lambda s, n: 1.0 + (0.25 - 1.0) * min(max(s / float(n - 1), 0.0), 1.0)   # refcv8_train.tf_ratio (default 1.0 -> 0.25)
    assert abs(tf(12477, 12478) - 0.25) < 1e-9 and abs(tf(12478, 24956) - 0.625) < 1e-3
