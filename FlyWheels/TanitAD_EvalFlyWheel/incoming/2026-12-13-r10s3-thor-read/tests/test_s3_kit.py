"""The kit's own integrity: derived files are exactly a rebuild (named, counted edits), unchanged copies keep their source blob, every script parses, nothing writes a go file, the navtrain-sample runners never
name navtest, and the S3 launcher / reach / reader the kit leans on are the landed ones."""
import hashlib
import os
import re
import subprocess
import sys

import pytest

import conftest as C
import kit3_layout as L

THOR = os.path.join(C.KIT, "thor")
CODE = os.path.join(C.KIT, "code")
DERIVED = ["thor_prep3.sh", "thor_s3_navtest_read.sh", "thor_s3_nt.sh", "thor_s3_eq.sh", "thor_s3_mech.sh", "thor_s3_roll_sample.sh", "thor_s3_score_sample.sh"]
HAND = ["thor_env.sh", "thor_s3_lib.sh", "thor_s3_sample.sh", "thor_s3_d1.sh", "thor_s3_eqhf.sh", "thor_run_queue3.sh", "thor_paths_check3.sh"]
KNOWN = {"thor_common.sh": "8d14816b", "thor_queue.sh": "db575d84", "x2x3/x2x3_env.sh": "979abeb7", "r10_reach.py": "5c62436c", "eq_a1xc.py": "7e5b2428", "thor_navtest_read.sh": "cbaa58c0"}   # MANIFEST.tsv of the first Thor kit


def blob(path):
    return L.blob_id(path)


def sh(args, cwd=None):
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cwd, timeout=300)


def test_derived_files_are_exactly_a_rebuild():
    r = sh([sys.executable, "-I", os.path.join(CODE, "build_thor_s3_scripts.py"), "--inc", C.INC, "--out", C.KIT, "--check"])
    assert r.returncode == 0 and "ZZBUILD OK" in r.stdout, r.stdout + r.stderr


def test_RED_a_hand_edit_of_a_derived_file_is_caught(tmp_path):
    for f in DERIVED:
        os.makedirs(tmp_path / "thor", exist_ok=True)
        (tmp_path / "thor" / f).write_bytes(open(os.path.join(THOR, f), "rb").read())
    (tmp_path / "thor" / "thor_s3_nt.sh").write_bytes(open(os.path.join(THOR, "thor_s3_nt.sh"), "rb").read() + b"# hand edit\n")
    r = sh([sys.executable, "-I", os.path.join(CODE, "build_thor_s3_scripts.py"), "--inc", C.INC, "--out", str(tmp_path), "--check"])
    assert r.returncode == 1 and "DIFFERS thor/thor_s3_nt.sh" in r.stdout


def test_RED_a_moved_source_aborts_the_build(tmp_path):
    inc = tmp_path / "inc"
    for rel in ("2026-12-13-thor-navtest-read/thor", "2026-12-13-thor-sample-reads/thor", "2026-12-06-a1xc-read/pod"):
        os.makedirs(inc / rel)
        for f in os.listdir(os.path.join(C.INC, rel)):
            if os.path.isfile(os.path.join(C.INC, rel, f)):
                (inc / rel / f).write_bytes(open(os.path.join(C.INC, rel, f), "rb").read())
    p = inc / "2026-12-13-thor-navtest-read/thor/thor_r10_nt.sh"
    p.write_bytes(p.read_bytes().replace(b"zerograd_gate.json", b"zerograd_gate2.json"))
    p.write_bytes(p.read_bytes().replace(b"R10STOPPED=0", b"R10STOPPED=1"))
    r = sh([sys.executable, "-I", os.path.join(CODE, "build_thor_s3_scripts.py"), "--inc", str(inc), "--out", str(tmp_path / "out")])
    assert r.returncode != 0 and "expected" in (r.stdout + r.stderr)


def test_unchanged_copies_keep_the_source_blob(tmp_path):
    rows = L.assemble(C.INC, str(tmp_path / "k"))
    n = 0
    for bid, dest, src, kind in rows:
        if kind == "unchanged":
            assert bid == blob(os.path.join(C.INC, src)), dest
            n += 1
        if dest in KNOWN:
            assert bid.startswith(KNOWN[dest]), (dest, bid)
    assert n == 17 and len(rows) == len(L.LAYOUT)


def test_RED_blob_compare_sees_a_changed_byte(tmp_path):
    rows = L.assemble(C.INC, str(tmp_path / "k"))
    p = tmp_path / "k" / "thor_queue.sh"
    p.write_bytes(p.read_bytes() + b"\n")
    assert blob(str(p)) != dict((d, b) for b, d, s, k in rows)["thor_queue.sh"]


def kit_files():
    return [os.path.join(THOR, f) for f in DERIVED + HAND] + [os.path.join(THOR, "s3_pins.env")]


@pytest.mark.parametrize("f", [os.path.basename(x) for x in kit_files()])
def test_bash_syntax_and_lf(f):
    p = os.path.join(THOR, f)
    assert b"\r" not in open(p, "rb").read(), "CRLF in " + f
    r = sh([C.BASH, "-n", p])
    assert r.returncode == 0, r.stderr


def test_RED_syntax_check_sees_a_broken_script(tmp_path):
    p = tmp_path / "bad.sh"
    p.write_bytes(b"if [ 1 = 1 ]; then\n")
    assert sh([C.BASH, "-n", str(p)]).returncode != 0


def test_no_reserved_names_and_short_paths():
    for root, _, files in os.walk(C.KIT):
        for f in files:
            assert os.path.splitext(f)[0].lower() not in ("aux", "con", "prn", "nul"), f
    longest = max(len(os.path.relpath(os.path.join(r, f), C.REPO).replace("\\", "/")) for r, _, fs in os.walk(C.KIT) for f in fs if "__pycache__" not in r and ".pytest" not in r)
    assert longest <= 200, longest


def test_no_clip_ids_or_host_addresses():
    pat = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|\b[\w.]+@[\w-]+\.(?:com|org|net|io)\b")
    for root, _, files in os.walk(C.KIT):
        if "__pycache__" in root or ".pytest" in root or os.sep + "results" in root:
            continue
        for f in files:
            if f.endswith((".sh", ".py", ".env", ".md")):
                t = open(os.path.join(root, f), encoding="utf-8").read()
                assert not pat.search(t), (f, pat.search(t).group(0))


GO_WRITE = re.compile(r"(>>?\s*\"?\$\{?(THOR_ACK|THOR_ACK_[A-Z0-9]+)\b|>>?\s*\"?[^\s]*AMENDMENT_ACK|tee\s+[^|;]*(THOR_ACK|AMENDMENT_ACK)|(cp|mv|touch|install|dd|sed -i)\s[^;|]*(THOR_ACK|AMENDMENT_ACK))")


@pytest.mark.parametrize("f", DERIVED + HAND)
def test_no_script_writes_a_go_file(f):
    for ln in open(os.path.join(THOR, f), encoding="utf-8").read().splitlines():
        if ln.lstrip().startswith("#"):
            continue
        assert not GO_WRITE.search(ln), (f, ln)


def test_RED_the_go_scan_sees_a_write():
    for bad in ('echo ok > $THOR_ACK', 'touch /home/nvidia/r8ns/nt/AMENDMENT_ACK_THOR_R10S3H_S0.txt', 'echo x | tee $THOR_ACK', 'echo ok >> "$THOR_ACK_SAMPLE"'):
        assert GO_WRITE.search(bad), bad


def test_the_go_is_only_ever_tested_for_non_empty():
    n = 0
    for f in DERIVED + HAND:
        for ln in open(os.path.join(THOR, f), encoding="utf-8").read().splitlines():
            if "THOR_ACK" in ln and not ln.lstrip().startswith("#") and "[" in ln:
                assert "[ -s $THOR_ACK ]" in ln or "[ -s $THOR_ACK ] ||" in ln or "-s $THOR_ACK" in ln, (f, ln)
                n += 1
    assert n >= 5


@pytest.mark.parametrize("f", ["thor_s3_sample.sh", "thor_s3_d1.sh", "thor_s3_mech.sh", "thor_s3_roll_sample.sh", "thor_s3_score_sample.sh"])
def test_the_sample_runners_never_open_navtest(f):
    t = open(os.path.join(THOR, f), encoding="utf-8").read()
    for bad in ("navtest_inputs", "$NT_INP", "smoke20_tokens.json\"", "$PREP/smoke20", "NT_BANK", "r8nt_score", "navtest/inputs"):
        assert bad not in t, (f, bad)
    assert "$SAMPLE_INP" in t or f in ("thor_s3_score_sample.sh",) or "--sample $SAMPLE" in t


def test_the_nt_runner_replaces_the_s2_run_finished_check_and_keeps_the_comparator_checks():
    t = open(os.path.join(THOR, "thor_s3_nt.sh"), encoding="utf-8").read()
    for gone in ("final_step\": *24956", "R10STOPPED", "STOPPED.json"):
        assert gone not in t, gone
    for kept in ("ZZREFUSE_a1xc_read_not_done", "ZZREFUSE_step_not_the_control_step", "ZZREFUSE_eq_a1xc_not_pass", "ZZREFUSE_lever_unreachable", "ZZREFUSE_no_go_ack", "s3_run_finished", "s3_card_sealed", "s3_d8e_check"):
        assert kept in t, kept


def test_pc_roll_nt_of_the_s3_runner_is_the_common_one_with_one_name_changed():
    common = open(os.path.join(C.INC, "2026-12-13-thor-navtest-read/thor/thor_common.sh"), encoding="utf-8").read()
    body = common[common.index("pc_roll_nt() {"):common.index("# ---- navtest scoring")]
    t = open(os.path.join(THOR, "thor_s3_nt.sh"), encoding="utf-8").read()
    mine = t[t.index("pc_roll_nt() {"):t.index('if stage_done smoke')]
    assert mine.strip() == body.replace("thor_navtest_read.sh", "thor_s3_navtest_read.sh").strip()
    e = open(os.path.join(THOR, "thor_s3_eqhf.sh"), encoding="utf-8").read()
    assert e[e.index("pc_roll_nt() {"):e.index('if stage_done smoke')].strip() == mine.strip()


def test_the_launcher_edits_are_the_pod_s3_launchers_edits():
    """build_r10_s3_launcher.py (pod kit) EDITS S1-S3 applied to the pod launcher give the pod's r10_s3_navtest_read.sh; the Thor launcher differs from it only by the first kit's own Thor edits."""
    pod_s3 = open(os.path.join(C.R10 if hasattr(C, "R10") else os.path.join(C.INC, "2026-12-07-r10-arm-read"), "pod", "r10_s3_navtest_read.sh"), encoding="utf-8").read()
    mine = open(os.path.join(THOR, "thor_s3_navtest_read.sh"), encoding="utf-8").read()
    for needle in ("r10_s3_tgpseam.py $T/r8ns_bridge_wrap.py", "ZZREFUSE_tgp_export; exit 18", 'case "$KNOCK" in none) ;;'):
        assert needle in pod_s3 and needle in mine, needle
    assert "gate_knockout.py" in mine and mine.count("B_POD CUDA") == 0 and "Thor CUDA" in mine


def test_the_reach_check_the_kit_leans_on_knows_both_s3_arms():
    sys.path.insert(0, os.path.join(C.INC, "2026-12-13-thor-navtest-read", "thor"))
    import importlib
    rr = importlib.import_module("r10_reach")
    assert {"r10s3h", "r10s3f"} <= set(rr.CHECKS)


def test_the_stop_record_the_run_finished_check_reads_is_what_the_supervisor_writes():
    sup = open(os.path.join(C.REPO, "stack", "ops", "sup_refcv7.sh"), encoding="utf-8").read()
    for key in ('"final_step": int(final_step)', 'extra["stop_at_step"] = int(stop_at)', 'extra["r10_stop"] = r10', '"zerograd_gate": zg'):
        assert key in sup, key
    run = open(os.path.join(C.REPO, "stack", "tanitad", "train", "r10_s3_run.py"), encoding="utf-8").read()
    assert '"stopped_at_step": int(step), "steps": self.steps' in run


# ---- D-S3-KITX2READ-1: the kit must ship what xtac_read.py loads relative to its own location ------------------------------------------------------------------------------------
X2_DIR = "2026-12-02-nt-a1-navtest-read/code"
X2_BLOBS = {X2_DIR + "/x2_read.py": "81c79d0f22ba34c8a91c0edf92704e845e983a54", X2_DIR + "/nt_decide_rules.py": "a8fbed1ec2e3a4ff237ac519b3187ef239858646"}   # git blobs at tip 9fe237df


def test_the_kit_ships_x2_read_and_its_sibling_at_the_path_xtac_read_expects(tmp_path):
    rows = {dest: (bid, kind) for bid, dest, src, kind in L.assemble(C.INC, str(tmp_path / "k"))}
    for dest, want in X2_BLOBS.items():
        assert dest in rows and rows[dest] == (want, "unchanged"), (dest, rows.get(dest))
        assert os.path.isfile(tmp_path / "k" / dest)
    xr = open(os.path.join(C.INC, "2026-12-11-xtac", "code", "xtac_read.py"), encoding="utf-8").read()
    assert 'INC = os.path.dirname(os.path.dirname(HERE))' in xr and 'os.path.join(INC, "2026-12-02-nt-a1-navtest-read", "code", "x2_read.py")' in xr


_JOIN = re.compile(r'os\.path\.join\(\s*INC\s*,((?:\s*"[^"]+"\s*,?)+)\)')


def test_every_kit_python_file_that_joins_INC_finds_its_target_in_the_kit_layout(tmp_path):
    """INC = dirname(dirname(HERE)) is the kit root once installed: each literal os.path.join(INC, "<incoming folder>", ...) of a shipped .py must resolve inside the assembled kit."""
    out = tmp_path / "k"
    L.assemble(C.INC, str(out))
    n = 0
    for dest, src, kind in L.LAYOUT:
        if kind != "unchanged" or not dest.endswith(".py"):
            continue
        text = open(os.path.join(C.INC, src), encoding="utf-8").read()
        if not re.search(r"^INC\s*=\s*os\.path\.dirname\(os\.path\.dirname\(HERE\)\)", text, re.M):
            continue
        for m in _JOIN.finditer(text):
            rel = re.findall(r'"([^"]+)"', m.group(1))
            kit_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.join(str(out), dest))))     # what INC is on Thor for this file
            assert os.path.isfile(os.path.join(kit_root, *rel)), (dest, rel)
            n += 1
    assert n >= 1                                                                        # the xtac_read.py join at least


def test_RED_the_INC_guard_sees_a_layout_without_x2_read(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LAYOUT", [r for r in L.LAYOUT if not r[0].endswith("/x2_read.py")])
    with pytest.raises(AssertionError):
        test_every_kit_python_file_that_joins_INC_finds_its_target_in_the_kit_layout(tmp_path)


def test_the_paths_check_lists_x2_read_and_the_rules_file():
    t = open(os.path.join(THOR, "thor_paths_check3.sh"), encoding="utf-8").read()
    for dest in X2_BLOBS:
        assert dest in t, dest
