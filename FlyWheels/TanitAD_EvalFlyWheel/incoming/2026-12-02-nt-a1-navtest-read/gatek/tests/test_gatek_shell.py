"""Structure / reachability pins for the pod runner and the roll script (they cannot run on the dev box; their CALLEES can be checked against them).
* the runner's constants: A1 EMA md5 (never the RAW ckpt md5), the prereg sha prefix, the go file, no write to the PRIORITY lock;
* every flag the runner passes to gatek_read.py exists in its argparse, and every REQUIRED argparse option is supplied (the runner's own command is
  rebuilt from the script text; a flag that drifted would otherwise fail only on the pod, after ~4 GPU hours);
* every gate_scale.py flag used by the shell is one gate_scale.py handles;
* the shipped prereg's sha256 is the sealed one; the verbatim _ref copies equal their pinned blobs (a stale instrument that still passes is the trap)."""
import hashlib
import os
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import gate_scale as GS  # noqa: E402
import gatek_read as GR  # noqa: E402

BASH = r"C:\Program Files\Git\bin\bash.exe"
POD = os.path.join(ROOT, "pod")
RUNNER = open(os.path.join(POD, "pod_gatek.sh"), encoding="utf-8").read()
ROLL = open(os.path.join(POD, "roll_gatek.sh"), encoding="utf-8").read()
EMA_MD5, RAW_MD5 = "0dcb5056cde01233cb43185d52cb0118", "e3190a46b908fcbbf296f1918240f5d6"
PREREG_SHA = "d449a8fb7ce923ad4a7ed6b954107131bfc6de0a6452b7c96c48489b619be01a"


def _code_lines(txt):
    return [ln for ln in txt.splitlines() if not ln.lstrip().startswith("#")]


@pytest.mark.parametrize("script", ["pod_gatek.sh", "roll_gatek.sh"])
def test_bash_syntax(script):
    if not os.path.exists(BASH):
        pytest.skip("no git bash")
    r = subprocess.run([BASH, "-n", os.path.join(POD, script).replace("\\", "/")], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr


def test_runner_constants():
    m = re.search(r"^A1_MD5_PREREG=([0-9a-f]{32})", RUNNER, re.M)
    assert m and m.group(1) == EMA_MD5 and m.group(1) != RAW_MD5
    assert GR.A1_EMA_MD5 == EMA_MD5
    assert "d449a8fb" in RUNNER and "GO_GATEK.txt" in RUNNER and "ZZREFUSE_no_go" in RUNNER and "ZZREFUSE_ckpt_md5" in RUNNER
    assert "dry" in RUNNER.lower() and "pc_args" in RUNNER and "pc_end" in RUNNER


def test_runner_never_touches_the_priority_lock_and_never_deletes():
    for txt in (RUNNER, ROLL):
        for ln in _code_lines(txt):
            assert "PRIORITY_refcv9" not in ln, ln
            assert not re.search(r"\brm\b|\bmv\b|rmdir", ln), ln
    assert "never writes" in RUNNER or "NEVER touches" in RUNNER


def test_runner_stage_order_and_markers():
    order = [RUNNER.index(x) for x in ("# ---- 1. SMOKE", "# ---- 2. FULL rolls", "# ---- 3. scoring", "# ---- 4. read")]
    assert order == sorted(order)
    for mk in ("ZZGKID_PASS", "ZZGKID_MUTATE_RED", "ZZGKVISIBLE", "ZZGKG1_PASS", "ZZGKG1MUT_RED", "ZZGATEK_ALL_DONE", "stage_mark smoke",
               "--tol 0", "--mutate"):
        assert mk in RUNNER, mk
    for tag in ("0p5:0.5", "2:2", "4:4"):
        assert tag in RUNNER
    assert "R8_LEGAL,R8_LEGAL_s1" in RUNNER and "x2x3_score_sample.sh" in RUNNER


def _runner_reader_flags():
    i = RUNNER.index('RD="python3 $GKK/gatek_read.py')
    j = RUNNER.index('pc_do "env PYTHONPATH', i)
    block = RUNNER[i:j]
    out = set()
    for tag in ("0p5", "2", "4"):
        out |= set(re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)", block.replace("${S}", tag)))
    return out


def test_runner_supplies_exactly_what_gatek_read_accepts():
    ap = GR.build_parser()
    accepted = {o for act in ap._actions for o in act.option_strings}
    required = {o for act in ap._actions if act.required for o in act.option_strings}
    got = _runner_reader_flags()
    assert got <= accepted, f"flags the runner passes that gatek_read does not accept: {sorted(got - accepted)}"
    assert required <= got, f"required gatek_read options the runner does not pass: {sorted(required - got)}"
    assert {"--k0p5-s0", "--k2-s1", "--rec-k4", "--g2-visible"} <= got


def test_shell_gate_scale_flags_are_handled_by_gate_scale():
    used = set()
    for ln in _code_lines(RUNNER + ROLL):
        if "gate_scale.py" in ln and "gatek_read" not in ln:
            used |= set(re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)", ln.split("gate_scale.py", 1)[1]))
    used.discard("--")
    assert {"--gate-scale", "--expect-layers", "--check-record", "--mutate"} <= used
    src = open(os.path.join(ROOT, "code", "gate_scale.py"), encoding="utf-8").read()
    for f in used:
        assert f'"{f}"' in src, f
    # the exact argvs of the shell, through the real CLI (rc 2 = a flag problem)
    assert GS.main(["--check-record", "none.json"]) == 2           # --gate-scale is mandatory here too


def test_the_shipped_prereg_is_the_sealed_one():
    p = os.path.join(ROOT, "PREREG_A1_GATE_SCALE.md")
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == PREREG_SHA
    assert GR.PREREG_SHA == PREREG_SHA
    assert open(os.path.join(ROOT, "PREREG_A1_GATE_SCALE.sha256.txt"), encoding="utf-8").read().startswith(PREREG_SHA)


def test_ref_copies_are_the_pinned_instruments():
    import json
    pins = json.load(open(os.path.join(HERE, "_ref", "PINS.json"), encoding="utf-8"))
    for rel, sha in pins.items():
        data = open(os.path.join(HERE, "_ref", rel), "rb").read()
        assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == sha, f"_ref/{rel} is not the pinned blob"
