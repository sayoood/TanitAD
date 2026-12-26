"""Static tests of the pod / Thor / dev scripts (they cannot be RUN here: no pod, Thor is training). Derivation is checked byte-for-byte, refusals by name."""
import os
import re
import shutil
import subprocess

import pytest

import build_r10_scripts as BS

KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP = os.environ.get("R10_EXPORT", "")
A1XC = os.path.join(EXP, "FlyWheels", "TanitAD_EvalFlyWheel", "incoming", "2026-12-06-a1xc-read") if EXP else ""
if not (A1XC and os.path.isdir(A1XC)):
    _repo = os.path.abspath(os.path.join(KIT, ".."))
    A1XC = os.path.join(_repo, "2026-12-06-a1xc-read")


def rd(p):
    return open(os.path.join(KIT, p), encoding="utf-8").read()


@pytest.mark.skipif(not os.path.isdir(A1XC), reason="A1X-C kit not found (set R10_EXPORT)")
def test_derived_files_equal_a_rebuild_from_the_a1xc_kit():
    for name, t in BS.build(A1XC).items():
        assert open(os.path.join(KIT, name), "rb").read() == t.encode("utf-8"), name


@pytest.mark.skipif(not os.path.isdir(A1XC), reason="A1X-C kit not found")
def test_RED_an_edit_whose_count_moved_aborts(tmp_path):
    d = tmp_path / "a1xc"
    shutil.copytree(A1XC, d)
    p = d / "pod" / "a1xc_navtest_read.sh"
    p.write_bytes(p.read_bytes().replace(b"AMENDMENT_ACK_A1XC.txt", b"AMENDMENT_ACK_ZZZ.txt", 1))
    with pytest.raises(SystemExit, match="expected 2"):
        BS.build(str(d))


def test_no_a1xc_names_survive_in_the_derived_executable_lines():
    for f in ("pod/r10_navtest_read.sh", "pod/pod_common_r10.sh"):
        live = [ln for ln in rd(f).splitlines() if not ln.lstrip().startswith("#")]
        assert not [ln for ln in live if re.search(r"a1xc|A1XC", ln) and "A1XC_X4C" not in ln], f


def test_the_go_gate_is_the_arms_own_file_and_no_script_writes_it():
    for f in ("pod/r10_navtest_read.sh", "pod/pod_common_r10.sh", "pod/pod_r10_nt.sh", "pod/r10_env.sh"):
        t = rd(f)
        assert not re.search(r">\s*\"?\$R10ACK", t) and "tee $R10ACK" not in t, f
    assert "R10ACK=$NTD/AMENDMENT_ACK_R10READ_" in rd("pod/r10_env.sh")
    assert "ZZREFUSE_no_go_ack" in rd("pod/r10_navtest_read.sh") and "ZZREFUSE_no_go_ack" in rd("pod/pod_r10_nt.sh")


def test_runner_refusals_exist_by_name_and_the_step_has_no_default():
    t = rd("pod/pod_r10_nt.sh")
    for z in ("ZZREFUSE_bad_arm", "ZZREFUSE_bad_step", "ZZREFUSE_a1xc_read_not_done", "ZZREFUSE_step_not_the_control_step", "ZZREFUSE_no_k0pod", "ZZREFUSE_run_not_done",
              "ZZREFUSE_run_not_final", "ZZREFUSE_missing_zerograd", "ZZREFUSE_no_go_ack", "ZZREFUSE_no_md5_list", "ZZREFUSE_md5_not_in_list", "ZZREFUSE_missing_input"):
        assert z in t, z
    assert not re.search(r"CH=\$\{1:-\d+\}", t) and not re.search(r"ARG_STEP=\$\{2:-\d+\}", t)       # the MM chooses the step (HANDOFF D1): no silent default
    assert "ZZR10NT_ALL_DONE_" in t and "pc_score_all" in t and "pc_end" in t


def test_env_refuses_an_unknown_arm_and_names_each_arm_distinctly():
    t = rd("pod/r10_env.sh")
    assert "ZZREFUSE_bad_arm" in t
    assert all(x in t for x in ("R10_TAG=rb", "R10_TAG=rs", "R10_TAG=rw"))


@pytest.mark.parametrize("f", ["pod/r10_env.sh", "pod/pod_common_r10.sh", "pod/r10_navtest_read.sh", "pod/pod_r10_nt.sh", "pod/r10_paths_check.sh", "dev/r10_pull_read.sh", "dev/mk_r10_md5.sh"])
def test_scripts_are_LF_and_parse(f):
    raw = open(os.path.join(KIT, f), "rb").read()
    assert b"\r\n" not in raw, "CRLF would break the pod run"
    bash = shutil.which("bash")
    if bash:
        assert subprocess.run([bash, "-n", os.path.join(KIT, f)], capture_output=True).returncode == 0


def test_items_tsv_format_and_paths_for_each_arm():
    for arm, up in BS.ARMS.items():
        lines = rd(f"thor/{arm}_items.tsv").strip().splitlines()
        assert len(lines) == 10 and all(len(ln.split("\t")) == 5 for ln in lines)
        assert {ln.split("\t")[0] for ln in lines} == {up + "M", up + "G", *[f"{up}E{s}" for s in BS.STEPS]}
        for ln in lines:
            g, k, src, dst, tail = ln.split("\t")
            assert src == dst.replace("/workspace/r8ns", "/home/nvidia/r8ns") and tail == "-" and k == "F"
            if g.endswith("G"):     # MM ruling D6: the minting gate's G-LIVE reading; gate dir and smoke ts are placeholders until the gate has run
                assert "@@FILL:gate_dir@@" in src and (src.endswith("/evidence/G-LIVE.json") or ("/smoke/@@FILL:smoke_ts@@/" in src and src.endswith("/metrics.jsonl")))
            else:
                assert f"/nt-{arm}-s0/" in src and "@@FILL" not in src
        assert sum(ln.startswith(up + "G\t") for ln in lines) == 2


def test_D6_pull_and_md5_refuse_while_a_gate_placeholder_remains_and_read_passes_the_glive_flags():
    pull, md5 = rd("dev/r10_pull_read.sh"), rd("dev/mk_r10_md5.sh")
    assert "ZZREFUSE_no_$v" in pull and "*@@FILL*" in pull and pull.count("need_glive") >= 3        # defined + pull + read
    assert "--glive-json" in pull and "--glive-metrics" in pull and "GLIVE_GATE_DIR" in pull and "GLIVE_SMOKE_TS" in pull
    assert "ZZREFUSE_placeholder_in_items" in md5 and "@@FILL" in md5
