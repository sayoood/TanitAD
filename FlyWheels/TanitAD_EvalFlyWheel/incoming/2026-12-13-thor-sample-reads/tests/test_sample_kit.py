"""The kit's static facts: every UNCHANGED file is the landed blob, every derived file equals a rebuild from its source, the scripts parse, the go files are never written, the repo rules hold."""
import os
import re
import subprocess
import sys

import pytest

import conftest as C
import kit2_layout as L
import build_thor_sample_scripts as B

UNCHANGED = {
    "thor_common.sh": "8d14816b5b5dbe29356114c9bd207eeea3d6903d",
    "thor_queue.sh": "db575d84e1647905900c1eb629938638f76d50d9",
    "thor_prep.sh": "fbcb4e9d72f2f32c8833bbc9fd72b0f915a6d231",
    "x2x3/x2x3_env.sh": "979abeb76b11539491f0c4bc2dbb3d1471a80ec4",
    "r10_reach.py": "de3b3b0a78d5c340a0b4f5cdae8b0a8ab8016f82",
    "r10_reach_attr.py": "8ae4001a6aff11c535ea70171f30afa598e54fda",
    "blobs/scrrw_attr_tree_sha256.tsv": "013b3cb5fbda7bcbdf4b0ee8407cff8a8bf8228f",
    "x2x3/x3_identity_check.py": "978bd75b7ce78a2128dbc7f2e2dd268ceb1ce6d3",
    "xtac/PREREG_XTAC.md": "8d6fd8cfe5f4300cafbde41a7e7ab1d216bf2588",
    "xtac/PREREG_XTAC.sha256.txt": "9650f1153fe5336fc692d8d4f1153be89da8b64b",
    "xtac/code/tac_probe.py": "04af3187e6100c17e7e27740b32b5f6fa0963a20",
    "xtac/code/build_xtac_gt.py": "e16405b6519b60bb2170cba71b3f1f7f135ac628",
    "xtac/code/xtac_read.py": "610be4eed38f13c71bd5fda9bc9f21ecb74bd388",
    "xtac/navsim_bars8.py": "a723223146266fa33638bfaa40730d38dc32a8bb",
    "xtac/paired_families_navsim.py": "f247570f9d686da321a30c3e0527a24012868da8",
    "scrrw/PREREG_SCR_REWEIGHT.md": "fb15fb5130bbf888ed54264a113598691915387f",
    "scrrw/PREREG_SCR_REWEIGHT.sha256.txt": "a760ee4bb8a38c59b9706405a158ffd8af05eb92",
    "scrrw/fan_dump_scr.py": "1b931318a953b24d0af5862180a3dd0a3a1f88a3",
    "scrrw/scr_core.py": "3ba892ce3b3a5c8e75c816d92ccc5f8fbdf2c111",
    "scrrw/fan_headroom.py": "24ba1cb4a9bc8a7884b7180d1abe8e952188782d",
}
OWN_SH = ["thor/thor_env.sh", "thor/thor_prep2.sh", "thor/thor_xtac.sh", "thor/thor_scrrw_dump.sh", "thor/roll_scr.sh", "thor/thor_run_queue2.sh", "thor/thor_paths_check2.sh"]


@pytest.fixture(scope="module")
def kit2(tmp_path_factory):
    d = tmp_path_factory.mktemp("kit2")
    return d, {r[1]: r[0] for r in L.assemble(C.INC, str(d))}


def test_every_unchanged_file_is_the_landed_blob(kit2):
    _, ids = kit2
    for k, want in UNCHANGED.items():
        assert ids[k] == want, k
    assert {r[0] for r in L.LAYOUT if r[2] == "unchanged"} == set(UNCHANGED)


def test_the_two_card_hashes_match_the_sealed_files(kit2):
    d, _ = kit2
    import hashlib
    for card, sha in (("xtac/PREREG_XTAC.md", "xtac/PREREG_XTAC.sha256.txt"), ("scrrw/PREREG_SCR_REWEIGHT.md", "scrrw/PREREG_SCR_REWEIGHT.sha256.txt")):
        h = hashlib.sha256(open(d / card, "rb").read()).hexdigest()
        assert open(d / sha, encoding="utf-8").read().split()[0] == h, card
    assert hashlib.sha256(open(d / "scrrw" / "PREREG_SCR_REWEIGHT.md", "rb").read()).hexdigest().startswith("56f5d72f")


def test_derived_files_equal_a_rebuild():
    assert B.main(["--inc", C.INC, "--out", C.KIT, "--check"]) == 0


def test_the_edit_counts_are_what_the_docs_say():
    assert {k: len(v) for k, v in B.EDITS.items()} == {"thor/thor_xtac.sh": 19, "thor/thor_scrrw_dump.sh": 14, "thor/roll_scr.sh": 2}


@pytest.mark.parametrize("rel", OWN_SH)
def test_scripts_parse(rel):
    p = subprocess.run([C.BASH, "-n", os.path.join(C.KIT, rel)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert p.returncode == 0, p.stderr


@pytest.mark.parametrize("rel", OWN_SH)
def test_no_script_writes_a_go_file(rel):
    s = open(os.path.join(C.KIT, rel), encoding="utf-8").read()
    for ln in s.splitlines():
        if ln.lstrip().startswith("#"):
            continue
        if re.search(r"(AMENDMENT_ACK|GO_SCRRW|\$THOR_ACK|\$SCR_GO|THOR_ACK_)", ln):
            assert not re.search(r"(>>?\s*\S*(AMENDMENT_ACK|GO_SCRRW|THOR_ACK|SCR_GO)|\b(tee|touch|cp|mv|install)\b[^|;]*(AMENDMENT_ACK|GO_SCRRW|THOR_ACK|SCR_GO))", ln), (rel, ln)


def test_no_script_names_navtest_data_for_reading():
    for rel in ("thor/thor_xtac.sh", "thor/thor_scrrw_dump.sh", "thor/roll_scr.sh"):
        s = open(os.path.join(C.KIT, rel), encoding="utf-8").read()
        for ln in s.splitlines():
            if ln.lstrip().startswith("#"):
                continue
            assert "$NT_INP" not in ln and "navtest_inputs" not in ln and "$PREP/smoke20" not in ln and "--split navtest" not in ln, (rel, ln)


def test_the_attribution_tree_list_is_complete_and_pinned():
    rows = [ln.split(" ", 1) for ln in open(os.path.join(C.KIT, "thor", "blobs", "scrrw_tree_blobs.tsv"), encoding="utf-8").read().splitlines()]
    assert len(rows) == 2380
    d = dict((r[1], r[0]) for r in rows)
    assert d["stack/tanitad/refs/refcv10_scorer.py"] == "426dfd7e45e2fd8bb57e4266281d47256997920c"
    sha_rows = open(os.path.join(C.INC, "2026-12-10-r10scr-attr", "thor", "r10scr_attr_tree_sha256.tsv"), encoding="utf-8").read().splitlines()
    assert {ln.split(" ", 1)[1] for ln in sha_rows} == set(d)


def test_repo_rules_on_the_new_files():
    bad_names = {"aux", "con", "prn", "nul"}
    for root, _, files in os.walk(C.KIT):
        if "__pycache__" in root or ".pytest_cache" in root:
            continue
        for f in files:
            assert f.split(".")[0].lower() not in bad_names, f
            rel = os.path.relpath(os.path.join(root, f), C.REPO if hasattr(C, "REPO") else C.INC).replace("\\", "/")
            assert len("FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-thor-sample-reads/" + os.path.relpath(os.path.join(root, f), C.KIT).replace("\\", "/")) <= 200
    uuid = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
    for rel in OWN_SH + ["code/build_thor_sample_scripts.py", "code/kit2_layout.py", "dev/scr_attr_tree_pack.py"]:
        s = open(os.path.join(C.KIT, rel), encoding="utf-8").read()
        assert not uuid.search(s), rel
        assert "root@" not in s and "-p 2" not in s, rel


def test_every_subprocess_in_the_python_files_that_reads_text_has_an_encoding():
    for rel in ("code/build_thor_sample_scripts.py", "code/kit2_layout.py", "dev/scr_attr_tree_pack.py", "code/mutate_refusals.py"):
        p = os.path.join(C.KIT, rel)
        if os.path.exists(p):
            s = open(p, encoding="utf-8").read()
            assert "text=True" not in s or "encoding=" in s, rel
