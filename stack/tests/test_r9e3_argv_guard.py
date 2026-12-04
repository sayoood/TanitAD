"""test_r9e3_argv_guard.py -- the ARGV-PATH guard of the read kits (`stack/ops/r9e3_read/r9e3_roll.sh`, `stack/ops/r9e2_read/r9e2_roll.sh`).  CPU only, no Thor, no GPU.  2026-12-04.

WHY: the loaders replay a checkpoint's config.json argv.  The R8 roll of the E3 read died 7 s in, after R9 had rolled 2 h 42 min, because R8's argv named a launch_tree/ that a disk
sweep had deleted.  The guard checks, BEFORE the GPU lock, that every absolute path string in each compared run's config.json exists.

  * the function is extracted from the roll script itself (between the `# >>> argv-paths` / `# <<< argv-paths` markers) and run in bash with a stub `abort`, so the test runs the REAL text.
  * one missing path in a fake run => refuses (names the path, the run, gate_exec_1.json); all present => passes; --dry prints PRESENT / MISSING and never aborts.
  * the call sits in the INPUTS stage, before take_lock (static check).
MUTATIONS (each must turn a test RED; verified by hand, see the hand-back): delete the `check_argv_paths R9 ...` call line => test_the_call_is_in_the_inputs_stage_before_the_lock RED;
make the function `return 0` first => the refusal tests RED.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {"r9e3": ROOT / "ops" / "r9e3_read" / "r9e3_roll.sh", "r9e2": ROOT / "ops" / "r9e2_read" / "r9e2_roll.sh"}
BASH = shutil.which("bash")


def _bash_ok():
    if not BASH:
        return False
    try:
        r = subprocess.run([BASH, "-c", "echo $BASH_VERSION"], capture_output=True, text=True, encoding="utf-8", timeout=60)
        return r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        return False


needs_bash = pytest.mark.skipif(not _bash_ok(), reason="no working bash")


def _func(script: Path) -> str:
    t = script.read_text(encoding="utf-8")
    m = re.search(r"# >>> argv-paths.*?# <<< argv-paths\n", t, re.S)
    assert m, f"{script.name} has no argv-paths guard block"
    return m.group(0)


def _bash_view(tmp_path: Path) -> str:
    """the absolute path of tmp_path AS BASH SEES IT (git-bash /c/..., WSL /mnt/c/...)."""
    r = subprocess.run([BASH, "-c", "pwd"], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60)
    return r.stdout.strip().replace("\r", "")


def _run(script: Path, tmp_path: Path, run_dir: Path, dry: bool):
    drv = tmp_path / "drv.sh"
    drv.write_text(
        "DRY=%d\nabort() { echo \"ABORT $1 -- $2\"; exit 3; }\n%s\ncheck_argv_paths R8 \"$1\"\necho GUARD-RETURNED\n" % (1 if dry else 0, _func(script)),
        encoding="utf-8", newline="\n")
    rd = subprocess.run([BASH, "-c", "pwd"], cwd=run_dir, capture_output=True, text=True, encoding="utf-8", timeout=60).stdout.strip().replace("\r", "")
    r = subprocess.run([BASH, drv.name, rd], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout.replace("\r", ""), r.stderr.replace("\r", "")


def _fake_run(tmp_path: Path, missing: bool):
    base = _bash_view(tmp_path)
    here = tmp_path / "launch_tree"
    here.mkdir()
    (here / "present_masks.json").write_text("{}", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    argv = {"--join-defect-masks": f"{base}/launch_tree/{'gone_masks.json' if missing else 'present_masks.json'}",
            "--other": f"{base}/launch_tree/present_masks.json", "--steps": "73280", "--ratio": "1/2"}
    (run / "config.json").write_text(json.dumps(argv), encoding="utf-8")
    (run / "gate_exec_1.json").write_text(json.dumps({"commit": "0" * 40}), encoding="utf-8")
    return run


@needs_bash
@pytest.mark.parametrize("kit", ["r9e3", "r9e2"])
def test_a_missing_argv_path_refuses_and_names_path_run_and_remedy(tmp_path, kit):
    run = _fake_run(tmp_path, missing=True)
    rc, out, err = _run(SCRIPTS[kit], tmp_path, run, dry=False)
    assert rc == 3, (out, err)
    assert "ABORT ARGV-PATH-MISSING" in out and "gone_masks.json" in out and "R8" in out
    assert "gate_exec_1.json" in out and "launch commit" in out
    assert "present_masks.json" not in re.search(r"do not exist:(.*?) -- the loader", out, re.S).group(1), "a PRESENT path was reported missing"
    assert "GUARD-RETURNED" not in out


@needs_bash
@pytest.mark.parametrize("kit", ["r9e3", "r9e2"])
def test_all_argv_paths_present_passes(tmp_path, kit):
    run = _fake_run(tmp_path, missing=False)
    rc, out, err = _run(SCRIPTS[kit], tmp_path, run, dry=False)
    assert rc == 0 and "GUARD-RETURNED" in out and "ABORT" not in out, (out, err)


@needs_bash
def test_dry_prints_present_and_missing_and_never_aborts(tmp_path):
    run = _fake_run(tmp_path, missing=True)
    rc, out, err = _run(SCRIPTS["r9e3"], tmp_path, run, dry=True)
    assert rc == 0 and "GUARD-RETURNED" in out and "ABORT" not in out, (out, err)
    assert re.search(r"\[dry\] require argv path R8 MISSING \S*gone_masks\.json", out)
    assert re.search(r"\[dry\] require argv path R8 PRESENT \S*present_masks\.json", out)
    assert "73280" not in out and "1/2" not in out, "a non-path string was treated as a path"


@needs_bash
def test_dry_with_no_config_says_not_checked(tmp_path):
    run = tmp_path / "norun"
    run.mkdir()
    rc, out, _ = _run(SCRIPTS["r9e3"], tmp_path, run, dry=True)
    assert rc == 0 and "NOT CHECKED" in out


def test_the_call_is_in_the_inputs_stage_before_the_lock():
    for kit, runs in (("r9e3", ("R9", "R8")), ("r9e2", ("K0", "K2"))):
        t = SCRIPTS[kit].read_text(encoding="utf-8")
        calls = [m.start() for r in runs for m in re.finditer(r"check_argv_paths %s \"\$RUN\d\"" % r, t)]
        assert len(calls) == 2, f"{kit}: want one guard call per compared run, got {len(calls)}"
        lock = t.index('take_lock "$LOCK_MAX_S" ||')
        assert max(calls) < lock, f"{kit}: the guard must run BEFORE the GPU lock"
        assert min(calls) > t.index("# ---- inputs, checked BEFORE the GPU lock"), f"{kit}: the guard belongs to the INPUTS stage"
