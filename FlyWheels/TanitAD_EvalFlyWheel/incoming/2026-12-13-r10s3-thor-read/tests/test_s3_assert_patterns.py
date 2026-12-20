"""The runners' text assertions must be able to match what their producers print.  ZZFAIL_tgp_export (Thor, 2026-12-20): thor_s3_nt.sh asserted `QQTGP \\[\\]` but the REAL producer
(r10_s3_tgpseam.py --check, main(): `bad = {}`, `print("QQTGP", json.dumps(bad))`) prints `QQTGP {}` for a valid export, so the assertion could never pass.  Here the REAL --check runs on small fixture seams and
the pattern is READ from the generated thor_s3_nt.sh (never re-typed) and applied with the same `grep -qE --` that pc_assert_grep uses."""
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import conftest as C

THOR = os.path.join(C.KIT, "thor")
SEAMTOOL = os.path.join(C.INC, "2026-12-07-r10-arm-read", "code", "r10_s3_tgpseam.py")
ARMS = ("R8_LEGAL", "R8_LEGAL_s1")


def nt_pattern(script="thor_s3_nt.sh"):
    t = open(os.path.join(THOR, script), encoding="utf-8").read()
    m = re.search(r"^pc_assert_grep '([^']*)' \S*tgp_export_check\.log ZZFAIL_tgp_export", t, re.M)
    assert m, "the runner has no tgp_export_check.log assertion"
    return m.group(1)


def grep_matches(pattern, text, tmp_path):
    f = tmp_path / "tgp_export_check.log"
    f.write_bytes(text.encode("utf-8"))
    r = subprocess.run([C.BASH, "-c", 'grep -qE -- "$1" "$2"', "x", pattern, f.as_posix()], capture_output=True, text=True)
    return r.returncode == 0


def write_seam(d, arm, valid):
    n = 4
    xy = np.full((n, 2), 1.5, np.float32)
    np.savez(os.path.join(d, f"seam_{arm}.npz"), token=np.array([f"t{i}" for i in range(n)]), tgp_xy=xy, tgp_valid=np.array(valid, dtype=bool))


def run_check(d, n=4):
    r = subprocess.run([sys.executable, "-I", SEAMTOOL, "--check", str(d), str(n)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    return r.returncode, r.stdout


def test_the_runners_tgp_assertion_matches_a_valid_export_and_the_real_producers_line(tmp_path):
    for a in ARMS:
        write_seam(tmp_path, a, [True, True, True, True])
    rc, out = run_check(tmp_path)
    assert rc == 0 and out.strip() == "QQTGP {}", (rc, out)
    assert grep_matches(nt_pattern(), out, tmp_path), (nt_pattern(), out)


def test_the_runners_tgp_assertion_rejects_an_invalid_export(tmp_path):
    write_seam(tmp_path, "R8_LEGAL", [False, False, False, False])      # no valid TGP row
    write_seam(tmp_path, "R8_LEGAL_s1", [True, True, True, True])
    rc, out = run_check(tmp_path)
    assert rc == 1 and out.startswith('QQTGP {"R8_LEGAL": ["no valid TGP row"]}'), (rc, out)
    assert not grep_matches(nt_pattern(), out, tmp_path), (nt_pattern(), out)


def test_RED_the_old_pattern_could_never_match_the_real_valid_line(tmp_path):
    for a in ARMS:
        write_seam(tmp_path, a, [True, True, True, True])
    rc, out = run_check(tmp_path)
    assert rc == 0
    assert not grep_matches(r"QQTGP \[\]", out, tmp_path)               # the pre-fix pattern: this is the defect


@pytest.mark.parametrize("line", ['QQTGP {"R8_LEGAL": ["no valid TGP row"]}', 'xQQTGP {}', 'QQTGP {} trailing', 'QQTGP []'])
def test_the_pattern_is_anchored_exact(line, tmp_path):
    assert not grep_matches(nt_pattern(), line + "\n", tmp_path)
