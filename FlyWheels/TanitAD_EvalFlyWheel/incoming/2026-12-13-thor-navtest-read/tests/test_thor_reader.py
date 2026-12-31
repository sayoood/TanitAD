"""code/thor_read.py: r10_read.py unchanged except the tier / backend string. RED: the unwrapped reader still says B_POD, so the wrapper is what makes the verdict say Thor."""
import os
import subprocess
import sys

from conftest import CODE, R10


def test_the_wrapper_changes_only_the_tier_string():
    import thor_read as T
    import r10_read as R
    assert "backend THOR" in R.TIER and "B_POD" not in R.TIER and R.TIER == T.THOR_TIER
    src = open(os.path.join(R10, "code", "r10_read.py"), encoding="utf-8").read()
    assert 'TIER = "T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, backend B_POD' in src       # RED: the shared reader, untouched, still names the pod


def test_the_wrapper_runs_isolated_and_reaches_the_readers_argparse():
    r = subprocess.run([sys.executable, "-I", os.path.join(CODE, "thor_read.py"), "--help"], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0 and "read" in r.stdout and "f_inf" in r.stdout, r.stderr[-400:]
