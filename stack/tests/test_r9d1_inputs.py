"""test_r9d1_inputs.py -- the D1 inputs builder (`stack/ops/r9d1_read/r9d1_inputs.py`), the D1 mode of the Thor roll (`r9e2_roll.sh`, R9E2_D1_MODE=1, proved by a DRY RUN) and
the D1 read env / dev-box resume scripts.  CPU only.  The role mapping (roll slot K2 = D1, slot K0 = K2) is the thing under test: a swap would read as evidence.

RED arms: a role map that says the opposite is REFUSED; a missing role map is REFUSED; a seed swap / an arm swap of an S6c file is REFUSED; D1 mode removed from the roll makes the
camera-blind roll and the E2 inputs / verdict come back in the dry run (so the dry-run structure check goes RED on a mutated driver).
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[1] / "ops"
D1OPS = OPS / "r9d1_read"
SH = OPS / "r9e2_read" / "r9e2_roll.sh"
_spec = importlib.util.spec_from_file_location("r9d1_inputs", D1OPS / "r9d1_inputs.py")
INP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(INP)
_spec = importlib.util.spec_from_file_location("r9_d1_verdict_i", OPS.parent / "scripts" / "r9_d1_verdict.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

ROLE_MAP = {"schema": "r9d1-role-map-v1", "slot_K2": {"is": "D1", "run": "/t/r9e3-K2M1N20_d1"}, "slot_K0": {"is": "K2", "run": "/t/r9e2-K2M1N20"}}


def _reads(rd: Path, role_map=ROLE_MAP):
    rd.mkdir(parents=True, exist_ok=True)
    for n in ("EVAL_K2.json", "EVAL_K0.json", "families_s0.json", "families_s1.json"):
        (rd / n).write_text(json.dumps({"n": n}), encoding="utf-8")
    if role_map is not None:
        (rd / "D1_ROLE_MAP.json").write_text(json.dumps(role_map), encoding="utf-8")


def _s6c(d: Path, slot, seed, trace_slot=None, infer_seed=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"S6C_{slot}_s{seed}.json").write_text(json.dumps({"rate": 0.1, "infer_seed": seed if infer_seed is None else infer_seed,
                                                            "trace": f"/o/E2_{trace_slot or slot}_mapsel/trace_s{seed}.npz"}), encoding="utf-8")


def test_roles_are_mapped_slot_K2_to_d1_and_slot_K0_to_k2(tmp_path):
    rd = tmp_path / "read"
    _reads(rd)
    for slot in ("K2", "K0"):
        for s in (0, 1):
            _s6c(tmp_path / "s6c", slot, s)
    inp = INP.build_inputs(rd, s6c_dir=tmp_path / "s6c")
    assert set(inp["seeds"]) == {"0", "1"} and all(tuple(r) == INP.SEED_KEYS for r in inp["seeds"].values())
    s0 = inp["seeds"]["0"]
    assert s0["eval_d1"].endswith("EVAL_K2.json") and s0["eval_k2"].endswith("EVAL_K0.json")          # roll slot K2 holds D1
    assert s0["s6c_d1"].endswith("S6C_K2_s0.json") and s0["s6c_k2"].endswith("S6C_K0_s0.json")
    assert inp["seeds"]["1"]["families"].endswith("families_s1.json") and inp["not_built"] == [] and inp["roles"]["slot_K2"]["is"] == "D1"
    assert (inp["d1_label"], inp["k2_label"]) == ("D1", "K2")
    assert str(rd / "D1_ROLE_MAP.json") in inp["provenance"]["sha256"]


def test_builder_output_passes_the_judges_closed_key_set(tmp_path):
    rd = tmp_path / "read"
    _reads(rd)
    inp = INP.build_inputs(rd)
    V.check_inputs_shape(inp)                                          # the judge's closed set accepts exactly what the builder writes
    assert inp["not_built"] == ["seed0.s6c_d1", "seed0.s6c_k2", "seed1.s6c_d1", "seed1.s6c_k2"]
    assert all(r["s6c_d1"] is None for r in inp["seeds"].values())


def test_RED_role_map_missing_or_swapped_is_refused(tmp_path):
    rd = tmp_path / "a"
    _reads(rd, role_map=None)
    with pytest.raises(SystemExit) as e:
        INP.build_inputs(rd)
    assert "REFUSED" in str(e.value) and "D1_ROLE_MAP" in str(e.value)
    rd2 = tmp_path / "b"
    _reads(rd2, role_map={"slot_K2": {"is": "K2"}, "slot_K0": {"is": "D1"}})
    with pytest.raises(SystemExit) as e:
        INP.build_inputs(rd2)
    assert "role swap" in str(e.value)


def test_RED_s6c_seed_swap_and_arm_swap_are_refused(tmp_path):
    rd = tmp_path / "read"
    _reads(rd)
    _s6c(tmp_path / "s", "K2", 1, infer_seed=0)
    with pytest.raises(SystemExit) as e:
        INP.build_inputs(rd, s6c_dir=tmp_path / "s")
    assert "infer_seed" in str(e.value)
    _s6c(tmp_path / "t", "K2", 0, trace_slot="K0")
    with pytest.raises(SystemExit) as e:
        INP.build_inputs(rd, s6c_dir=tmp_path / "t")
    assert "role swap" in str(e.value)


def test_missing_required_read_files_refuse_and_main_writes_the_file(tmp_path):
    rd = tmp_path / "read"
    _reads(rd)
    (rd / "families_s1.json").unlink()
    with pytest.raises(SystemExit) as e:
        INP.build_inputs(rd)
    assert "families_s1.json" in str(e.value)
    (rd / "families_s1.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "INPUTS.json"
    assert INP.main(["--rd", str(rd), "--out", str(out)]) == 0 and json.loads(out.read_text(encoding="utf-8"))["schema"] == "r9d1-inputs-v1"


# ------------------------------------------------------------------------------------------------------ the Thor roll in D1 mode (DRY RUN)
def _bash():
    for c in (shutil.which("bash"), "C:/Program Files/Git/usr/bin/bash.exe", "C:/Program Files/Git/bin/bash.exe"):
        if c and Path(c).exists() and "System32" not in c:
            return c
    return None


BASH = _bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="no (non-WSL) bash on this box")


def _pins(text):
    return re.search(r'^PINS="([^"]+)"', text, re.M).group(1).split()


def _dry(tmp_path, script=SH, d1=True, env_script=None):
    out = tmp_path / "out"
    env = {k: f"/thor/{k.lower()}" for k in _pins(SH.read_text(encoding="utf-8"))}
    env.update(R9E2_OUT=out.as_posix(), R9E2_DRY="1", R9E2_PY="/thor/py", R9E2_TREE="/thor/tree", R9E2_K0_RUN="/thor/k2arm", R9E2_K2_RUN="/thor/d1arm")
    if d1:
        env["R9E2_D1_MODE"] = "1"
    e = dict(os.environ, MSYS_NO_PATHCONV="1", PYTHONDONTWRITEBYTECODE="1")
    for k in list(e):
        if k.startswith(("R9E2_", "L1_", "PF_", "R8_")):
            e.pop(k)
    e.update(env)
    r = subprocess.run([BASH, Path(script).as_posix()], capture_output=True, text=True, encoding="utf-8", env=e, timeout=120, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout.replace("\r", ""), r.stderr.replace("\r", ""), out


def _dry_lines(out):
    return [ln for ln in out.splitlines() if ln.startswith("[dry] ") and not ln.startswith("[dry] require")]


@needs_bash
def test_d1_mode_dry_run_skips_camblind_and_the_e2_verdict_and_keeps_the_rest(tmp_path):
    rc, out, err, outdir = _dry(tmp_path)
    assert rc == 0, (out, err)
    dry = _dry_lines(out)
    joined = "\n".join(dry)
    assert "camblind_roll_r9_e2.py" not in joined and "--mode camblind" not in joined and "r9e2_inputs.py" not in joined and "r9_e2_verdict.py" not in joined
    assert "ZZR9E2ROLL-CAMBLIND-SKIPZZ" in out and "ZZR9E2ROLL-D1-ROLL-DONEZZ" in out and "ZZR9E2ROLL-DRY-DONEZZ" in out and "ZZR9E2ROLL-VERDICT-DONEZZ" not in out
    assert "D1_ROLE_MAP.json (slot K2 = D1 = /thor/d1arm ; slot K0 = K2 = /thor/k2arm)" in out
    for needle in ("run_battery_r9_e2.py", "r9_e1_dump.py", "mapsel_roll_r9_e2.py", "r9_e2_families.py --mode families", "r9_e1_eval.py", "r9_e2_distkeep.py"):
        assert needle in joined, needle
    assert sum("flock -w" in ln for ln in dry) == 1                                   # still ONE lock hold
    assert not outdir.exists()                                                          # a dry run touches nothing
    assert len([ln for ln in out.splitlines() if "[dry] require nonempty" in ln and "/S6C_K" in ln]) == 4        # the S6c gate is unchanged


@needs_bash
def test_the_e2_path_is_unchanged_when_d1_mode_is_off(tmp_path):
    rc, out, err, outdir = _dry(tmp_path, d1=False)
    assert rc == 0, (out, err)
    joined = "\n".join(_dry_lines(out))
    assert "camblind_roll_r9_e2.py" in joined and "--mode camblind" in joined and "r9e2_inputs.py" in joined and "r9_e2_verdict.py" in joined
    assert "D1_ROLE_MAP" not in out and "CAMBLIND-SKIP" not in out and "D1-ROLL-DONE" not in out


@needs_bash
def test_RED_a_roll_without_the_d1_branches_would_run_camblind_and_the_e2_verdict(tmp_path):
    """Mutate the driver (strip every D1 branch) and run it in D1 mode: the camera-blind roll and the E2 judge come back, i.e. the D1 checks above go RED."""
    t = SH.read_text(encoding="utf-8")
    m = t.replace('D1="${R9E2_D1_MODE:-0}"', 'D1=0', 1)
    assert m != t
    p = tmp_path / "mut" / "r9e2_roll.sh"
    p.parent.mkdir()
    p.write_text(m, encoding="utf-8", newline="\n")
    rc, out, err, _ = _dry(tmp_path, script=p)
    joined = "\n".join(_dry_lines(out))
    assert rc == 0 and "camblind_roll_r9_e2.py" in joined and "r9_e2_verdict.py" in joined and "D1-ROLL-DONE" not in out


@needs_bash
def test_env_and_resume_scripts_parse_and_the_resume_dry_run_names_the_d1_judge(tmp_path):
    for n in ("r9d1_read_env.thor.sh", "r9d1_s6c_resume.sh"):
        assert subprocess.run([BASH, "-n", (D1OPS / n).as_posix()], capture_output=True, stdin=subprocess.DEVNULL).returncode == 0, n
        assert b"\r" not in (D1OPS / n).read_bytes(), f"{n} must be LF only"
    env_txt = (D1OPS / "r9d1_read_env.thor.sh").read_text(encoding="utf-8")
    for needle in ("r9e3-${_D1V}_d1", "runs/r9e2-$_D1V", "R9E2_D1_MODE=1", "D1_READ"):
        assert needle in env_txt
    e = dict(os.environ, MSYS_NO_PATHCONV="1", R9E2_DRY="1", R9E2_PY="/py", R9E2_RD="/rd", R9E2_MS_ROOT="/ms", R9E2_SPLIT="/s.json", R9E2_MAPSEL_CODE="/mc", R9E2_OPS="/e2ops",
             R9D1_OPS="/d1ops", R9D1_VERDICT="/v/r9_d1_verdict.py", R9D1_ROLE_MAP="/rd/D1_ROLE_MAP.json")
    r = subprocess.run([BASH, (D1OPS / "r9d1_s6c_resume.sh").as_posix()], capture_output=True, text=True, encoding="utf-8", env=e, stdin=subprocess.DEVNULL, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "r9d1_inputs.py" in r.stdout and "r9_d1_verdict.py" in r.stdout and "r9_e2_verdict.py" not in r.stdout and "r9e2_inputs.py" not in r.stdout
    assert len(re.findall(r"s6c_dev\.py", r.stdout)) == 4


@needs_bash
@pytest.mark.parametrize("arm", ["K2M1N20", "K2DC", "K2DC02"])
def test_the_env_reads_the_arm_it_is_given(arm):
    """MM 2026-11-14: the env was hard-wired to K2M1N20; the E3 arm is the E2 GO arm (K2DC is in its E2 gate). SOURCED with the landed E2 env
    beside it, it must point both slots at that arm's runs and keep the D1 OUT dir and mode."""
    env = (D1OPS / "r9d1_read_env.thor.sh").as_posix()
    r = subprocess.run([BASH, "-c", f'source "{env}" {arm} && printf "%s|%s|%s|%s" "$R9E2_K0_RUN" "$R9E2_K2_RUN" "$R9E2_OUT" "$R9E2_D1_MODE"'],
                       capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=60,
                       env=dict(os.environ, MSYS_NO_PATHCONV="1"))
    assert r.returncode == 0, r.stderr
    d1dir = "r9e3-K2DC02-d1" if arm == "K2DC02" else f"r9e3-{arm}_d1"      # K2DC02's real D1 run dir has a DASH (MEASURED on Thor 2026-11-29)
    assert r.stdout.split("|") == [f"/home/nvidia/r8ns/r9e2/runs/r9e2-{arm}", f"/home/nvidia/r8ns/r9e3/runs/{d1dir}",
                                   "/home/nvidia/r8ns/r9e3/runs/D1_READ", "1"]


@needs_bash
def test_RED_a_k2dc02_env_with_the_old_underscore_dir_or_without_the_arm_would_fail(tmp_path):
    """MUTATION arm: the K2DC02 env mutated two ways must each make the K2DC02 expectation FAIL -- (a) the dash dir replaced by `_d1`, (b) K2DC02 dropped from the accepted arms."""
    src = (D1OPS / "r9d1_read_env.thor.sh").read_text(encoding="utf-8")
    assert 'r9e3-K2DC02-d1' in src and "K2M1N20|K2DC|K2DC02)" in src
    muts = {"underscore": src.replace('_D1DIR="r9e3-K2DC02-d1"', '_D1DIR="r9e3-K2DC02_d1"'), "arm_dropped": src.replace("K2M1N20|K2DC|K2DC02)", "K2M1N20|K2DC)")}
    for name, text in muts.items():
        assert text != src, name
        d = tmp_path / name
        shutil.copytree(D1OPS.parent / "r9e2_read", d.parent / name / "r9e2_read", dirs_exist_ok=True)
        (d.parent / name / "r9d1_read").mkdir(exist_ok=True)
        mp = d.parent / name / "r9d1_read" / "r9d1_read_env.thor.sh"
        mp.write_text(text, encoding="utf-8", newline="\n")
        r = subprocess.run([BASH, "-c", f'source "{mp.as_posix()}" K2DC02 && printf "%s" "$R9E2_K2_RUN"'], capture_output=True, text=True, encoding="utf-8",
                           stdin=subprocess.DEVNULL, timeout=60, env=dict(os.environ, MSYS_NO_PATHCONV="1"))
        assert not (r.returncode == 0 and r.stdout == "/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02-d1"), (name, "mutation did not go RED", r.stdout)


@needs_bash
@pytest.mark.parametrize("args", ["", "K2", "K0", "K2DC02X", "K2DC03"])
def test_the_env_refuses_a_missing_or_unknown_arm(args):
    env = (D1OPS / "r9d1_read_env.thor.sh").as_posix()
    r = subprocess.run([BASH, "-c", f'source "{env}" {args}; echo "rc=$?|$R9E2_K2_RUN"'], capture_output=True, text=True, encoding="utf-8",
                       stdin=subprocess.DEVNULL, timeout=60, env=dict(os.environ, MSYS_NO_PATHCONV="1"))
    assert "rc=0|" not in r.stdout and "r9e3-" not in r.stdout, (r.stdout, r.stderr)
