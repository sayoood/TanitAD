"""The SELFIX read's pod / dev scripts: derivation, pins, env per arm, the selfix tree installer, the runners (FAKE POD: copies of the scripts with /workspace and /home/nvidia rewritten into a tmp dir, a fake
python3 shim and a fake `$PY` that answers only for the reach and the threshold-quote tools) and the dev pull (FAKE pod.sh; no ssh, no network, nothing outside tmp_path). Every refusal has a RED arm."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

import build_selfix_scripts as BS
import quote_progress_threshold as QT
import test_d8 as D8                                   # the arm-read kit's fake-pod harness (module-level test_* are NOT imported into this namespace)
from conftest import ARM_KIT, EXP, INC, KIT

BASH, need_bash, SCR_COMMIT, _io = D8.BASH, D8.need_bash, D8.SCR_COMMIT, D8._io
ATTR_KIT = os.path.join(INC, "2026-12-10-r10scr-attr")
PAYLOAD = os.path.join(KIT, "payload", "refcv10_scorer.py")
PAYLOAD_BYTES = open(PAYLOAD, "rb").read()
PATCH_BLOB = hashlib.sha1(b"blob %d\0" % len(PAYLOAD_BYTES) + PAYLOAD_BYTES).hexdigest()
PATCH_SHA = hashlib.sha256(PAYLOAD_BYTES).hexdigest()
SELFIX_ID = f"{SCR_COMMIT}_selfix_{PATCH_BLOB[:8]}"
NEW_PODS = ("r10_env_selfix.sh", "pod_common_r10selfix.sh", "r10_navtest_read_selfix.sh", "pod_r10_selfix_nt.sh", "pod_r10_selfix_eq.sh", "r10_selfix_tree_install.sh")
ARMS = (("sv", "veto"), ("sp", "ep_geom"))


def rd(p):
    return open(os.path.join(KIT, p), encoding="utf-8").read()


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# derivation and static pins
# --------------------------------------------------------------------------------------------------------------------------------------------------------
def test_derived_files_equal_a_rebuild_from_the_attribution_kit():
    for name, t in BS.build(ATTR_KIT).items():
        assert open(os.path.join(KIT, name), "rb").read() == t.encode("utf-8"), name


def test_RED_an_edit_whose_count_moved_aborts(tmp_path):
    d = tmp_path / "attrkit"
    shutil.copytree(ATTR_KIT, d, ignore=shutil.ignore_patterns("tests", "results", "thor", "dev", "code", "payload"))
    p = d / "pod" / "pod_r10_attr_nt.sh"
    p.write_bytes(p.read_bytes().replace(b"r10_reach_attr.py --pkg-code", b"r10_reach_attrX.py --pkg-code", 1))
    with pytest.raises(SystemExit, match="expected 1"):
        BS.build(str(d))


def test_the_selfix_launchers_source_the_selfix_env_and_never_the_arm_or_attr_env():
    for f in ("pod/pod_common_r10selfix.sh", "pod/r10_navtest_read_selfix.sh", "pod/pod_r10_selfix_nt.sh", "pod/pod_r10_selfix_eq.sh", "pod/r10_selfix_tree_install.sh"):
        live = [ln for ln in rd(f).splitlines() if not ln.lstrip().startswith("#")]
        assert not [ln for ln in live if re.search(r"^\s*(\.|source)\s+\S*(r10_env|r10_env_attr|pod_common_r10|pod_common_r10attr)\.sh|bash\s+\S*r10_navtest_read(_attr)?\.sh", ln)], f
        assert not [ln for ln in live if re.search(r"r10_reach_attr|r10_attr_|R10_ATTR|_attr\b|ZZREFUSE_eval_rank_not_blended", ln)], f
    assert ". $K/r10_env_selfix.sh" in rd("pod/pod_common_r10selfix.sh") and "r10_navtest_read_selfix.sh" in rd("pod/pod_common_r10selfix.sh")


def test_the_whole_difference_in_the_env_is_arm_tag_dir_tree_and_the_mode():
    t = rd("pod/r10_env_selfix.sh")
    assert "SELFIX_MODE=veto" in t and "SELFIX_MODE=ep_geom" in t and "R10_TAG=$SELFIX_ARM" in t and "export TANITAD_R10_EVAL_RANK=$SELFIX_MODE" in t
    assert "R10TREE=${R10TREE}_selfix" in t and "R10X=$NTD/r10read/r10scr_selfix_$SELFIX_ARM" in t
    assert not re.search(r"R10RUN=|CFG=|R10_TREE_COMMIT=|R10_BATT=|R10_OVERRIDE_REL=", t), "run dir / config / pinned commit / battery dir must come from the arm env unchanged"
    assert not re.search(r">\s*\"?\$R10ACK", t) and "tee $R10ACK" not in t


def test_the_go_file_is_its_own_and_no_script_writes_it_or_deletes_anything_or_uses_ssh():
    for f in ("pod/r10_env_selfix.sh", "pod/pod_r10_selfix_nt.sh", "pod/pod_r10_selfix_eq.sh", "pod/pod_common_r10selfix.sh", "pod/r10_selfix_tree_install.sh", "dev/r10_selfix_pull_read.sh"):
        live = "\n".join(ln for ln in rd(f).splitlines() if not ln.lstrip().startswith("#"))
        assert not re.search(r">\s*\"?\$R10ACK", live), f
        assert not re.search(r"\brm\b|\brmdir\b|\bmv -f\b|\bshred\b|\bscp\b|\bssh\b|\bsftp\b", live), f
    assert "AMENDMENT_ACK_R10READ_R10SCR_SELFIX.txt" in rd("pod/r10_env_selfix.sh")


def test_refusals_exist_by_name():
    t = rd("pod/pod_r10_selfix_nt.sh")
    for z in ("ZZREFUSE_bad_selfix_arm", "ZZREFUSE_eval_rank_not_$SELFIX_MODE", "ZZREFUSE_progress_threshold", "r10_reach_selfix.py", "--out-selfix", "$R10_SELFIX_TREE_ID", "ZZR10NT_ALL_DONE_${R10_ARMU}",
              "quote_progress_threshold.py", "--navsim-threshold-json"):
        assert z in t, z
    for z in ("ZZREFUSE_target_exists", "ZZREFUSE_arm_tree", "ZZREFUSE_payload_sha256", "ZZREFUSE_payload_blob", "ZZREFUSE_tree_sha256", "ZZREFUSE_tree_missing", "ZZREFUSE_tree_extra_files",
              "ZZREFUSE_no_sha256_list", "ZZREFUSE_no_payload", "ZZREFUSE_tree_not_verified", "ZZR10SELFIXTREE_OK"):
        assert z in rd("pod/r10_selfix_tree_install.sh"), z


def test_the_pins_equal_the_deliverable_and_the_sha_list_names_every_arm_tree_file():
    env = rd("pod/r10_env_selfix.sh")
    assert f"R10_SELFIX_PATCH_BLOB={PATCH_BLOB}" in env and f"R10_SELFIX_PATCH_SHA256={PATCH_SHA}" in env, "the env pins are stale: payload changed (regenerate the two constants)"
    rows = [ln.split(" ", 1) for ln in rd("thor/r10scr_selfix_tree_sha256.tsv").splitlines()]
    blobs = [ln.split(" ", 1)[1] for ln in open(os.path.join(ARM_KIT, "thor", "r10scr_tree_blobs.tsv"), encoding="utf-8").read().splitlines()]
    assert [r[1] for r in rows] == blobs and len(rows) == 2380 and all(len(r[0]) == 64 for r in rows)
    assert open(os.path.join(ATTR_KIT, "thor", "r10scr_attr_tree_sha256.tsv"), "rb").read() == open(os.path.join(KIT, "thor", "r10scr_selfix_tree_sha256.tsv"), "rb").read()
    if EXP and os.path.isfile(os.path.join(EXP, "stack", "tanitad", "refs", "refcv10_scorer.py")):       # the export's scorer IS the payload
        assert open(os.path.join(EXP, "stack", "tanitad", "refs", "refcv10_scorer.py"), "rb").read() == PAYLOAD_BYTES


def test_the_env_floor_equals_the_scorers_constant_and_the_TODO_is_still_there():
    m = re.search(r"^EP_GEOM_FLOOR_M = ([0-9.]+)\r?$", PAYLOAD_BYTES.decode("utf-8"), re.M)
    assert m and f"R10_SELFIX_EP_FLOOR_M={m.group(1)}" in rd("pod/r10_env_selfix.sh")
    assert "TODO(pod-side quote)" in PAYLOAD_BYTES.decode("utf-8")


def test_new_files_are_LF_only_short_paths_no_reserved_names_no_uuids():
    uu = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
    for root, _d, files in os.walk(KIT):
        if any(s in root for s in ("__pycache__", ".pytest_cache")):
            continue
        for f in files:
            p = os.path.join(root, f)
            rel = "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-r10scr-selfix/" + os.path.relpath(p, KIT).replace("\\", "/")
            assert len(rel) <= 200, rel
            assert os.path.splitext(f)[0].lower() not in ("aux", "con", "prn", "nul"), rel
            b = open(p, "rb").read()
            if f.endswith(".pt") or b"\0" in b:
                continue
            if f != "refcv10_scorer.py":                                   # the payload keeps the CRLF endings of the file it is
                assert b"\r" not in b, rel
            assert not uu.search(b.decode("utf-8", "replace")), rel


@pytest.mark.parametrize("f", NEW_PODS)
def test_scripts_parse(f):
    assert subprocess.run([BASH, "-n", os.path.join(KIT, "pod", f)], capture_output=True).returncode == 0


def test_dev_script_parses():
    assert subprocess.run([BASH, "-n", os.path.join(KIT, "dev", "r10_selfix_pull_read.sh")], capture_output=True).returncode == 0


def test_generator_check_prints_nothing_and_exits_0():
    r = subprocess.run([sys.executable, "-I", os.path.join(KIT, "code", "build_selfix_scripts.py"), "--attr-kit", ATTR_KIT, "--out", KIT, "--check"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "", r.stdout + r.stderr


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# the progress-threshold quote
# --------------------------------------------------------------------------------------------------------------------------------------------------------
def _quote(tmp_path, files, expect=5.0):
    root = tmp_path / "navsim_src"
    for rel, txt in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    out = tmp_path / "pt.json"
    rc = QT.main(["--roots", str(root), "--expect-m", str(expect), "--out", str(out)])
    return rc, json.loads(out.read_text())


def test_quote_finds_the_dataclass_default_and_names_file_and_line(tmp_path):
    rc, j = _quote(tmp_path, {"pdm/pdm_scorer.py": "class PDMScorerConfig:\n    progress_weight: float = 5.0\n    progress_distance_threshold: float = 5.0\n"})
    assert rc == 0 and j["match"] is True and j["value_m"] == 5.0 and j["where"].endswith("pdm_scorer.py:3")


def test_RED_quote_refuses_a_different_value_nothing_found_or_two_values(tmp_path):
    rc, j = _quote(tmp_path / "a", {"x.py": "progress_distance_threshold = 4.0\n"})
    assert rc == 3 and j["match"] is False and j["value_m"] == 4.0
    rc, j = _quote(tmp_path / "b", {"x.py": "nothing = 1\n"})
    assert rc == 3 and j["match"] is False and j["found"] == []
    rc, j = _quote(tmp_path / "c", {"a.py": "progress_distance_threshold: float = 5.0\n", "b.yaml": "progress_distance_threshold: 6.0\n"})
    assert rc == 3 and j["match"] is False and j["value_m"] is None


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# the fake pod
# --------------------------------------------------------------------------------------------------------------------------------------------------------
class SPod(D8.Pod):
    def __init__(self, root):
        super().__init__(root)
        for f in NEW_PODS:
            self.rw(os.path.join(KIT, "pod", f), f"{self.K}/{f}")
        self.selfix_tree = f"{self.C}/tree_r10_r10scr_{SCR_COMMIT[:12]}_selfix"
        self.arm_tree = f"{self.C}/tree_r10_r10scr_{SCR_COMMIT[:12]}"

    def populate_selfix(self, arm="sv", *, selfix_tree=True, eq="pass", reach="PASS", reach_selfix="PASS", quote="PASS", ack=True, **kw):
        kw.setdefault("eq", None)
        self.populate("r10scr", **kw)
        if ack:
            self.put(f"{self.NTD}/AMENDMENT_ACK_R10READ_R10SCR_SELFIX.txt", "go\n")
        if selfix_tree:
            shutil.copytree(_io(self.arm_tree), _io(self.selfix_tree))
            self.put(f"{self.selfix_tree}/TREE_COMMIT.txt", f"{SCR_COMMIT} selfix tree (fake)\n")
        if eq:
            tc = SELFIX_ID if eq == "pass" else (SCR_COMMIT if eq == "armTree" else SELFIX_ID)
            self.put(f"{self.NTD}/r10read/r10scr_selfix_{arm}/eq_a1xc/EQ_A1XC.json", json.dumps({"verdict": "FAIL" if eq == "fail" else "PASS", "tree_commit": tc}, indent=1) + "\n")
        self.put(f"{self.h}/venvs/tanitad-train/bin/python",
                 '#!/bin/bash\ncase "$1" in\n'
                 '*r10_reach_selfix.py) out=""; oa=""; while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; [ "$1" = --out-selfix ] && oa=$2; shift; done; '
                 f'printf \'{{"verdict": "{reach}"}}\\n\' > "$out"; printf \'{{"verdict": "{reach_selfix}"}}\\n\' > "$oa";;\n'
                 '*quote_progress_threshold.py) out=""; while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done; '
                 f'if [ "{quote}" = PASS ]; then printf \'{{"match": true}}\\n\' > "$out"; else printf \'{{"match": false}}\\n\' > "$out"; fi;;\nesac\n')


@pytest.fixture
def pod(tmp_path):
    return SPod(tmp_path / "fakepod")


def source_env(pod, arm, eq=False, show="R10TREE R10_ARM_TREE TANITAD_REPO R8_LAUNCH_TREE PYTHONPATH R10_TAG R10X X23 R10RUN CFG R10ACK R10_SELFIX_TREE_ID TANITAD_R10_EVAL_RANK R8_BATTERY_CODE R10_ARMU SELFIX_MODE"):
    script = ("export R10_EQ_A1XC=1; " if eq else "") + f"export SELFIX_ARM={arm}; . {pod.K}/r10_env_selfix.sh; " + "; ".join(f'echo "{v}=${{{v}}}"' for v in show.split())
    p = subprocess.run([BASH, "-c", script], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=_io(pod.root), env=dict(os.environ, TANITAD_R10_EVAL_RANK="heads"))
    return dict(ln.split("=", 1) for ln in p.stdout.splitlines() if "=" in ln), p.stdout + p.stderr


@need_bash
@pytest.mark.parametrize("arm,mode", ARMS)
def test_env_selfix_has_exactly_the_arm_differences(pod, arm, mode):
    base, _ = D8.source_env(pod, "r10scr")
    v, out = source_env(pod, arm)
    c12 = SCR_COMMIT[:12]
    assert v["R10_TAG"] == arm and v["SELFIX_MODE"] == mode and v["TANITAD_R10_EVAL_RANK"] == mode, out        # the lever overrides even an inherited `heads`
    assert v["R10TREE"] == f"{pod.C}/tree_r10_r10scr_{c12}_selfix" and v["R10_ARM_TREE"] == f"{pod.C}/tree_r10_r10scr_{c12}"
    assert v["TANITAD_REPO"] == v["R8_LAUNCH_TREE"] == v["R10TREE"] and v["PYTHONPATH"].startswith(f"{v['R10TREE']}/stack:{v['R10TREE']}/taniteval:")
    assert v["R10X"] == f"{pod.NTD}/r10read/r10scr_selfix_{arm}" and v["X23"] == v["R10X"]
    assert v["R10RUN"] == base["R10RUN"] and v["CFG"] == base["CFG"] == f"{pod.NTD}/runs/nt-r10scr-s0/config.json"
    assert v["R8_BATTERY_CODE"] == f"{pod.C}/batt_r10_r10scr_{c12}"
    assert v["R10ACK"].endswith("AMENDMENT_ACK_R10READ_R10SCR_SELFIX.txt") and v["R10_SELFIX_TREE_ID"] == SELFIX_ID and v["R10_ARMU"] == f"R10SCR_SELFIX_{arm.upper()}"


@need_bash
def test_RED_env_refuses_without_a_valid_arm(pod):
    for arm in ("", "xx", "heads"):
        v, out = source_env(pod, arm)
        assert "ZZREFUSE_no_selfix_arm" in out and "R10TREE" not in v, out


@need_bash
@pytest.mark.parametrize("arm,mode", ARMS)
def test_env_selfix_eq_mode_keeps_A1s_bridge_config_the_base_battery_and_its_own_dir_with_the_mode_still_exported(pod, arm, mode):
    v, out = source_env(pod, arm, eq=True)
    arm_eq, _ = D8.source_env(pod, "r10scr", eq=True)
    assert v["CFG"] == arm_eq["CFG"] and v["CFG"] != f"{pod.NTD}/runs/nt-r10scr-s0/config.json", out
    assert v["X23"] == f"{pod.NTD}/r10read/r10scr_selfix_{arm}/eq_a1xc" and v["R8_BATTERY_CODE"] == f"{pod.C}/batt"
    assert v["R10TREE"].endswith("_selfix") and v["TANITAD_R10_EVAL_RANK"] == mode


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# pod_r10_selfix_nt.sh
# --------------------------------------------------------------------------------------------------------------------------------------------------------
@need_bash
@pytest.mark.parametrize("arm,mode", ARMS)
def test_nt_dry_green_lists_the_selfix_reach_tool_the_arm_tag_and_dirs(pod, arm, mode):
    pod.populate_selfix(arm)
    rc, out = pod.run("pod_r10_selfix_nt.sh", arm, "21837", "--dry")
    bad = [m for m in ("no_arm_tree_commit", "arm_tree", "arm_config", "arm_batt", "arm_eval_override", "lever_unreachable", f"eval_rank_not_{mode}", "eq_a1xc_not_pass", "no_go_ack", "progress_threshold", "bad_selfix_arm")
           if f"DRY_WOULD_REFUSE ZZREFUSE_{m}" in out]
    assert not bad and "ZZDRY_END" in out, out
    assert f"r10_reach_selfix.py --mode {mode} --pkg-code" in out and "--out-selfix" in out and f"{pod.NTD}/r10read/r10scr_selfix_{arm}/r10_reach_selfix.json" in out
    assert f"--expect-tree {pod.selfix_tree}" in out and f"--config {pod.NTD}/runs/nt-r10scr-s0/config.json" in out
    assert f"bash {pod.K}/r10_navtest_read_selfix.sh {arm} " in out and f"{pod.NTD}/r10read/r10scr_selfix_{arm}/navtest/{arm}/" in out, out
    assert ("quote_progress_threshold.py" in out) == (arm == "sp") and ("--navsim-threshold-json" in out) == (arm == "sp"), out


@need_bash
@pytest.mark.parametrize("arm,mode", ARMS)
@pytest.mark.parametrize("kw,marker", [
    (dict(selfix_tree=False), "arm_tree"),
    (dict(ack=False), "no_go_ack"),
    (dict(eq=None), "eq_a1xc_not_pass"),
    (dict(eq="fail"), "eq_a1xc_not_pass"),
    (dict(eq="armTree"), "eq_a1xc_not_pass"),                  # an EQ record that names the ARM tree, not the patched one, is not an EQ on the patched tree
    (dict(config=False), "arm_config"),
    (dict(reach_selfix="FAIL"), "eval_rank_not_MODE"),
    (dict(reach="FAIL"), "lever_unreachable"),
])
def test_RED_nt_dry_lists_each_refusal(pod, arm, mode, kw, marker):
    pod.populate_selfix(arm, **kw)
    rc, out = pod.run("pod_r10_selfix_nt.sh", arm, "21837", "--dry")
    if marker == "eval_rank_not_MODE":
        assert "DRY_ASSERT: grep -qE" in out and "r10_reach_selfix.json" in out and f"ZZREFUSE_eval_rank_not_{mode}" in out, out
    elif marker == "lever_unreachable":
        assert "ZZREFUSE_lever_unreachable" in out, out
    else:
        assert f"DRY_WOULD_REFUSE ZZREFUSE_{marker}" in out, out


@need_bash
def test_RED_nt_bad_arm_and_the_P_only_quote_refusal_in_dry(pod):
    pod.populate_selfix("sp")
    for bad in ("", "ra", "blended"):
        rc, out = pod.run("pod_r10_selfix_nt.sh", bad, "21837", "--dry")
        assert rc == 9 and "ZZREFUSE_bad_selfix_arm" in out, out
    rc, out = pod.run("pod_r10_selfix_nt.sh", "sp", "21837", "--dry")
    assert "DRY_ASSERT: grep -qE '\"match\": *true'" in out and "ZZREFUSE_progress_threshold" in out, out
    rc, out = pod.run("pod_r10_selfix_eq.sh", "zz", "--dry")
    assert rc == 9 and "ZZREFUSE_bad_selfix_arm" in out, out


@need_bash
@pytest.mark.parametrize("arm,mode", ARMS)
def test_RED_nt_live_refuses_by_name_and_exits_before_any_roll(tmp_path, arm, mode):
    def fresh(name, **kw):
        p = SPod(tmp_path / name)
        p.populate_selfix(arm, **kw)
        return p.run("pod_r10_selfix_nt.sh", arm, "21837")
    rc, out = fresh("a", reach_selfix="FAIL")                  # the per-mode check is a FAIL (e.g. the env was unset in the build): refuse BEFORE the EQ gate and any roll
    assert rc == 10 and f"ZZREFUSE_eval_rank_not_{mode}" in out and "ZZROLLED" not in out and "ZZREFUSE_eq_a1xc_not_pass" not in out, out
    rc, out = fresh("b", reach="FAIL")
    assert rc == 10 and "ZZREFUSE_lever_unreachable" in out and f"ZZREFUSE_eval_rank_not_{mode}" not in out, out
    rc, out = fresh("c", eq="armTree")
    assert rc == 10 and "ZZREFUSE_eq_a1xc_not_pass" in out and "ZZROLLED" not in out, out
    rc, out = fresh("d", selfix_tree=False)
    assert rc == 10 and "ZZREFUSE_arm_tree" in out, out
    rc, out = fresh("e", ack=False)
    assert rc == 10 and "ZZREFUSE_no_go_ack" in out, out
    rc, out = fresh("f", quote="FAIL")
    if arm == "sp":
        assert rc == 10 and "ZZREFUSE_progress_threshold" in out and "ZZROLLED" not in out, out          # P only: the floor is not a quoted fact -> no roll
    else:
        assert "ZZREFUSE_progress_threshold" not in out, out


@need_bash
@pytest.mark.parametrize("arm,mode", ARMS)
def test_nt_live_with_every_gate_green_goes_past_the_selfix_gates(pod, arm, mode):
    pod.populate_selfix(arm)
    rc, out = pod.run("pod_r10_selfix_nt.sh", arm, "21837")
    for m in ("arm_tree", "arm_config", "lever_unreachable", f"eval_rank_not_{mode}", "eq_a1xc_not_pass", "no_go_ack", "progress_threshold"):
        assert f"ZZREFUSE_{m}" not in out, out
    assert "ZZREFUSE_missing_input" in out, "the next gate (the kit's input list) is reached; the fake pod lacks the NavSim inputs"


@need_bash
def test_nt_bad_step_and_no_default_step(pod):
    pod.populate_selfix("sv")
    rc, out = pod.run("pod_r10_selfix_nt.sh", "sv", "12345", "--dry")
    assert "ZZREFUSE_bad_step" in out
    rc, out = pod.run("pod_r10_selfix_nt.sh", "sv", "--dry")
    assert "ZZREFUSE_bad_step" in out and "''" in out


@need_bash
@pytest.mark.parametrize("arm,mode", ARMS)
def test_the_driver_environment_without_the_mode_is_refused_by_name(pod, arm, mode):
    """deliberate regression: the launcher's env file is bypassed (a driver that exports the OTHER mode) -> ZZREFUSE_eval_rank_not_<mode> in dry and live."""
    pod.populate_selfix(arm)
    other = "veto" if mode == "ep_geom" else "ep_geom"
    src = open(_io(f"{pod.K}/r10_env_selfix.sh"), encoding="utf-8").read()
    assert "export TANITAD_R10_EVAL_RANK=$SELFIX_MODE" in src
    pod.put(f"{pod.K}/r10_env_selfix.sh", src.replace("export TANITAD_R10_EVAL_RANK=$SELFIX_MODE", f"export TANITAD_R10_EVAL_RANK={other}"))
    rc, out = pod.run("pod_r10_selfix_nt.sh", arm, "21837", "--dry")
    assert f"DRY_WOULD_REFUSE ZZREFUSE_eval_rank_not_{mode}" in out, out


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# pod_r10_selfix_eq.sh
# --------------------------------------------------------------------------------------------------------------------------------------------------------
@need_bash
@pytest.mark.parametrize("arm,mode", ARMS)
def test_eq_runner_dry_names_the_patched_tree_and_the_arms_own_dir(pod, arm, mode):
    pod.populate_selfix(arm, eq=None)
    a1c = f"{pod.NTD}/x4c/navtest/xc_SMOKE20/bridge_navtest"
    for a in ("R8_LEGAL", "R8_LEGAL_s1"):
        pod.put(f"{a1c}/rows_{a}.jsonl", "{}\n")
    pod.put(f"{pod.K}/../a1xc/a1xc_md5.txt", "d" * 32 + f"  {pod.NTD}/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt\n")
    rc, out = pod.run("pod_r10_selfix_eq.sh", arm, "--dry")
    assert "DRY_WOULD_REFUSE ZZREFUSE_eq_config" not in out and "DRY_WOULD_REFUSE ZZREFUSE_arm_tree" not in out, out
    eqd = f"{pod.NTD}/r10read/r10scr_selfix_{arm}/eq_a1xc"
    assert f"{eqd}/navtest/eq_{SCR_COMMIT[:12]}_selfix_SMOKE20" in out and f"--tree-commit {SELFIX_ID} --out {eqd}/EQ_A1XC.json" in out and "ZZDRY_END" in out, out
    assert f"{pod.NTD}/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt" in out and f"ZZR10EQ_FAIL_R10SCR_SELFIX_{arm.upper()}" in out


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# r10_selfix_tree_install.sh: the arm tree + exactly one patched file
# --------------------------------------------------------------------------------------------------------------------------------------------------------
def _fake_arm_tree(pod):
    """A 3-file arm tree whose scorer is the ARM's (pre-patch) bytes; returns the sha256 list text. The payload is the real deliverable."""
    arm_scorer = b"# the arm's scorer\n"
    files = {"stack/tanitad/refs/refcv10_scorer.py": arm_scorer, "stack/tanitad/refs/refc_v3.py": b"# model\n", "taniteval/x.py": b"x = 1\n"}
    for rel, b in files.items():
        pod.put(f"{pod.arm_tree}/{rel}", b)
    pod.put(f"{pod.arm_tree}/TREE_COMMIT.txt", f"{SCR_COMMIT} arm tree (fake)\n")
    return "".join(f"{hashlib.sha256(b).hexdigest()} {rel}\n" for rel, b in files.items()), files


def _install(pod, listing, *extra):
    lp = pod.put(f"{pod.root}/list.tsv", listing)
    return pod.run("r10_selfix_tree_install.sh", *extra, env={"PAY": PAYLOAD.replace("\\", "/"), "LIST": lp})


@need_bash
def test_tree_install_builds_verifies_and_renames_into_place_changing_exactly_one_file(pod):
    listing, files = _fake_arm_tree(pod)
    rc, out = _install(pod, listing, "--dry")
    assert rc == 0 and "ZZR10SELFIXTREE_DRY_END" in out and not os.path.exists(_io(pod.selfix_tree)), out
    rc, out = _install(pod, listing)
    assert rc == 0 and "ZZR10SELFIXTREE_OK files=3" in out, out
    changed = [rel for rel, b in files.items() if open(_io(f"{pod.selfix_tree}/{rel}"), "rb").read() != b]
    assert changed == ["stack/tanitad/refs/refcv10_scorer.py"]
    assert open(_io(f"{pod.selfix_tree}/stack/tanitad/refs/refcv10_scorer.py"), "rb").read() == PAYLOAD_BYTES
    assert open(_io(f"{pod.arm_tree}/stack/tanitad/refs/refc_v3.py"), "rb").read() == b"# model\n"                      # the arm tree is untouched
    assert PATCH_BLOB in open(_io(f"{pod.selfix_tree}/TREE_COMMIT.txt")).read() and open(_io(f"{pod.selfix_tree}/TREE_COMMIT.txt")).read().split()[0] == SCR_COMMIT
    assert not [d for d in os.listdir(_io(pod.C)) if ".tmp." in d]
    rc, out = _install(pod, listing)
    assert rc == 10 and "ZZREFUSE_target_exists" in out                                                                 # never overwritten


@need_bash
def test_RED_tree_install_refuses_by_name_and_installs_nothing(tmp_path):
    def fresh(name, mutate=None, listing_mut=None):
        p = SPod(tmp_path / name)
        listing, files = _fake_arm_tree(p)
        if mutate:
            mutate(p)
        if listing_mut:
            listing = listing_mut(listing)
        return p, _install(p, listing)
    p, (rc, out) = fresh("a", mutate=lambda p: p.put(f"{p.arm_tree}/stack/tanitad/refs/refc_v3.py", b"# model TAMPERED\n"))
    assert rc == 11 and "ZZREFUSE_tree_sha256 stack/tanitad/refs/refc_v3.py" in out and not os.path.exists(_io(p.selfix_tree)), out
    p, (rc, out) = fresh("b", mutate=lambda p: p.put(f"{p.arm_tree}/stack/extra.py", b"# not in the list\n"))
    assert rc == 11 and "ZZREFUSE_tree_extra_files" in out and not os.path.exists(_io(p.selfix_tree)), out
    p, (rc, out) = fresh("c", mutate=lambda p: os.remove(_io(f"{p.arm_tree}/taniteval/x.py")))
    assert rc == 11 and "ZZREFUSE_tree_missing taniteval/x.py" in out and not os.path.exists(_io(p.selfix_tree)), out
    p, (rc, out) = fresh("d", mutate=lambda p: p.put(f"{p.arm_tree}/TREE_COMMIT.txt", "fb47a583 old\n"))
    assert rc == 10 and "ZZREFUSE_arm_tree" in out, out
    p, (rc, out) = fresh("e", listing_mut=lambda l: "\n".join(x for x in l.splitlines() if "refcv10_scorer" not in x) + "\n")
    assert rc == 10 and "ZZREFUSE_patch_file_not_in_list" in out, out
    p = SPod(tmp_path / "f")
    listing, _ = _fake_arm_tree(p)
    bad = p.put(f"{p.root}/payload_bad.py", b"# not the deliverable\n")
    rc, out = p.run("r10_selfix_tree_install.sh", env={"PAY": bad, "LIST": p.put(f"{p.root}/l.tsv", listing)})
    assert rc == 10 and "ZZREFUSE_payload_sha256" in out and not os.path.exists(_io(p.selfix_tree)), out
    p = SPod(tmp_path / "g")
    rc, out = p.run("r10_selfix_tree_install.sh", env={"PAY": PAYLOAD.replace("\\", "/"), "LIST": p.put(f"{p.root}/l.tsv", "x y\n")})
    assert rc == 10 and "ZZREFUSE_arm_tree" in out, out


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# dev/r10_selfix_pull_read.sh (fake pod.sh)
# --------------------------------------------------------------------------------------------------------------------------------------------------------
def _fake_pod_sh(tmp_path, arm):
    fx = tmp_path / "fx"
    for rel in (f"r10read/r10scr_selfix_{arm}/navtest/{arm}/scores_navtest/r8nt_{arm}_R8_LEGAL/r8nt_{arm}_R8_LEGAL.csv", f"r10read/r10scr_selfix_{arm}/eq_a1xc/EQ_A1XC.json",
                f"r10read/r10scr_selfix_{arm}/r10_reach_selfix.json", f"r10read/r10scr_selfix_{arm}/navtest/{arm}/selfix_stats.json"):
        p = fx / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("fake\n")
    sh = tmp_path / "pod.sh"
    log = str(tmp_path / "pod_cmds.log").replace("\\", "/")
    sh.write_text(f'#!/bin/bash\necho "$1" >> {log}\ntar cf - -C {str(fx).replace(chr(92), "/")} r10read\n', encoding="utf-8", newline="\n")
    return str(sh).replace("\\", "/"), log


def _pull(tmp_path, phase, arm="", **env):
    sh, log = _fake_pod_sh(tmp_path, arm or "sv")
    e = dict(os.environ, POD_SH=sh, READKIT=(EXP or ARM_KIT).replace("\\", "/"), WA=str(tmp_path / "WA").replace("\\", "/"), **env)
    for k in ("STEP", "A1XC_SELECTION", "GLIVE_GATE_DIR", "GLIVE_SMOKE_TS"):
        if k not in env:
            e.pop(k, None)
    p = subprocess.run([BASH, os.path.join(KIT, "dev", "r10_selfix_pull_read.sh"), phase, *([arm] if arm else [])], capture_output=True, text=True, encoding="utf-8", errors="replace", env=e, timeout=120)
    return p.returncode, p.stdout + p.stderr, log


@pytest.mark.skipif(not BASH, reason="git-bash not found")
@pytest.mark.parametrize("arm", ("sv", "sp"))
def test_pull_streams_only_the_arms_paths_from_the_pod_and_lands_them_under_WA(tmp_path, arm):
    rc, out, log = _pull(tmp_path, "pull", arm, STEP="21837")
    cmd = open(log).read()
    assert rc == 0 and f"r10read/r10scr_selfix_{arm}/navtest/{arm}/scores_navtest" in cmd and f"r10read/r10scr_selfix_{arm}/eq_a1xc/EQ_A1XC.json" in cmd and "r10_reach_selfix.json" in cmd, out + cmd
    assert "selfix_stats.json" in cmd and "progress_threshold.json" in cmd
    assert "runs/nt-" not in cmd and "r10read/r10scr/" not in cmd and "r10scr_attr" not in cmd and "rm " not in cmd                 # read-only on the pod; never the arm / attr read's dir
    assert os.path.exists(tmp_path / "WA" / arm / "r10read" / f"r10scr_selfix_{arm}" / "eq_a1xc" / "EQ_A1XC.json")


@pytest.mark.skipif(not BASH, reason="git-bash not found")
def test_RED_pull_refusals_by_name(tmp_path):
    rc, out, _ = _pull(tmp_path, "pull", "sv")
    assert rc == 9 and "ZZREFUSE_no_STEP" in out
    rc, out, _ = _pull(tmp_path, "pull", "sv", STEP="24956")
    assert rc == 9 and "ZZREFUSE_bad_STEP" in out
    rc, out, _ = _pull(tmp_path, "pull", "ra", STEP="21837")
    assert rc == 9 and "ZZREFUSE_bad_arm" in out
    rc, out, _ = _pull(tmp_path, "read", "", STEP="21837")
    assert rc == 9 and "ZZREFUSE_no_A1XC_SELECTION" in out
    sel = tmp_path / "sel.json"
    sel.write_text("{}")
    rc, out, _ = _pull(tmp_path, "read", "", STEP="21837", A1XC_SELECTION=str(sel).replace("\\", "/"), GLIVE_GATE_DIR="gate_@@FILL:gate_dir@@", GLIVE_SMOKE_TS="x")
    assert rc == 9 and "ZZREFUSE_no_GLIVE_GATE_DIR" in out
    rc, out, _ = _pull(tmp_path, "zzz", "", STEP="21837")
    assert rc == 2
