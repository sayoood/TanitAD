"""The ./_ref files are verbatim copies of three repo files (a shim for a box with no importable ``taniteval``).  A copy that drifts from its
source is a stale instrument that still passes, so: inside the repo, each copy must equal the repo file by git blob hash (MM 2026-12-03).
Outside a repo tree (the dev-box build folder) the pin cannot be checked and the test says so by skipping."""
import hashlib
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PINS = {  # copy (relative to ./_ref) -> repo path; blob hashes as of origin/agent/arch-inf-20260803 @ b58440d7
    "taniteval/ci.py": ("taniteval/taniteval/ci.py", "4f17fe11458d593978c3d303c48ee2aece356158"),
    "taniteval/bench/navsim/bridge.py": ("taniteval/taniteval/bench/navsim/bridge.py", "f5f2d82cf867f2911ea9ebc8c62f4d75949dfbb4"),
    "taniteval/adapters/navsim_ci.py": ("taniteval/adapters/navsim_ci.py", "ecffa36c6b608a2b92ccc9b6f0f34cc21bb2306a"),
}


def _blob(path: str) -> str:
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _repo_root():
    d = HERE
    for _ in range(12):
        if os.path.exists(os.path.join(d, "taniteval", "adapters", "navsim_ci.py")):
            return d
        nd = os.path.dirname(d)
        if nd == d:
            return None
        d = nd
    return None


@pytest.mark.parametrize("copy", sorted(PINS))
def test_ref_copy_is_the_pinned_blob(copy):
    assert _blob(os.path.join(HERE, "_ref", copy)) == PINS[copy][1], f"_ref/{copy} is not the pinned blob"


@pytest.mark.parametrize("copy", sorted(PINS))
def test_ref_copy_equals_repo_file(copy):
    root = _repo_root()
    if root is None:
        pytest.skip("not inside a repo tree: the copy-vs-source pin is checked only in-repo")
    src = os.path.join(root, PINS[copy][0])
    assert _blob(os.path.join(HERE, "_ref", copy)) == _blob(src), f"_ref/{copy} has drifted from {PINS[copy][0]}: re-copy it and update the pin"
