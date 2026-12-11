"""MM ruling D9 (2026-12-10, pre-data): R10-WPS's read tree and eval override are pinned like R10-SCR's (D8 / D8(e))."""
import os
import subprocess

import pytest

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WPS = "36e701cab85228089498b9144ef71db712fdc3e2"


def _env_src():
    return open(os.path.join(KIT, "pod", "r10_env.sh"), encoding="utf-8").read()


def test_r10wps_commit_is_pinned_and_r10bev_stays_unpinned():
    s = _env_src()
    assert f"  r10wps) R10_TREE_COMMIT={WPS};;" in s
    assert "  r10scr) R10_TREE_COMMIT=3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e;;" in s      # control: D8's pin is untouched
    assert "r10bev) R10_TREE_COMMIT" not in s                                            # R10-BEV has no launch at a pinned commit yet


def test_r10wps_override_is_its_gate_s_file():
    assert "  r10wps) R10_OVERRIDE_REL=stack/ops/refcv8nt_eval_remap_thor.json;;" in _env_src()


def test_r10wps_tree_items_line():
    ln = open(os.path.join(KIT, "thor", "r10wps_tree_items.tsv"), encoding="utf-8").read().splitlines()
    assert len(ln) == 1
    g, mode, src, dst, lst = ln[0].split("\t")
    assert (g, mode) == ("R10WPST", "L") and src.endswith(f"launch_tree_r10wps_{WPS[:12]}") and dst.endswith(f"r10wps_{WPS[:12]}") and lst.endswith("r10wps_tree_files.txt")


def test_r10wps_tree_lists_match_the_generator():
    files = open(os.path.join(KIT, "thor", "r10wps_tree_files.txt"), encoding="utf-8").read().splitlines()
    blobs = open(os.path.join(KIT, "thor", "r10wps_tree_blobs.tsv"), encoding="utf-8").read().splitlines()
    assert len(files) == 2218 and len(blobs) == 2385
    assert all(f.startswith(("stack/", "taniteval/")) and not f.startswith(("stack/experiments/", "taniteval/results/")) for f in files)
    assert "stack/tanitad/eval/refcv7_loader.py" in files                                # the G-EVAL fix this commit carries


@pytest.mark.parametrize("arm,want", [("r10wps", f"tree_r10_r10wps_{WPS[:12]}"), ("r10bev", "tree_r10_r10bev_UNPINNED")])
def test_sourcing_the_env_resolves_the_tree(arm, want, tmp_path):
    bash = None
    for c in (r"C:\Program Files\Git\bin\bash.exe", "/bin/bash", "/usr/bin/bash"):
        if os.path.exists(c):
            bash = c
            break
    if bash is None:
        pytest.skip("no bash")
    # only the D8 block is exercised: a stub sets the names x2x3_env.sh would have set
    src = _env_src()
    i, j = src.index("# ---- MM RULING D8 (2026-12-10)"), src.index("# ---- MM RULING D8(e)")
    block = src[i:j]
    sh = tmp_path / "t.sh"
    sh.write_text(f"C=/c; R=/r; R10_ARM={arm}\n" + block + "\necho TREE=$R10TREE\n", encoding="utf-8", newline="\n")
    out = subprocess.run([bash, str(sh)], capture_output=True, text=True, encoding="utf-8").stdout
    assert f"TREE=/c/{want}" in out
