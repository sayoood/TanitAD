"""R10S3-READKIT, pod side (opt-in S3 arms in pod/r10_env.sh + pod/pod_r10_nt.sh), in the FAKE POD of test_d8.py (dry runs; nothing is rolled). The S2 arms' lines are unchanged: OFF-identity is
pinned (their finished check is still `final_step 24956`, their run dir still `nt-<arm>-s0`). Needs git-bash and the export's A1 x2x3_env.sh (R10_EXPORT)."""
import json
import os
import re

import pytest

import test_d8 as D8
from test_d8 import Pod, need_bash, source_env


@pytest.fixture
def pod(tmp_path):
    return Pod(tmp_path / "fakepod")


def _s3_populate(pod, arm="r10s3h", seed=0, stop=21837, argv=None, final=None):
    """The files pod_r10_nt.sh checks before the D8 block, for an S3 arm: run nt-<arm>-s<seed> with its config.json argv and summary."""
    n = pod.NTD
    run = f"{n}/runs/nt-{arm}-s{seed}"
    pod.put(f"{n}/x4c/pod_a1xc_nt.out", "chosen=21837\nZZNT_ALL_DONE\n")
    pod.put(f"{n}/x2x3/pod_k0.out", "ZZK0POD_DONE\n")
    fs = stop if final is None else final
    pod.put(f"{run}/summary.json", json.dumps({"done": True, "step": fs, "final_step": fs, "r10_stop": {"stopped_at_step": stop, "steps": 24956}}) + "\n")
    pod.put(f"{run}/config.json", json.dumps({"argv": argv if argv is not None else ["--steps", "24956", "--stop-at-step", str(stop)]}) + "\n")
    pod.put(f"{run}/zerograd_gate.json", "{}\n")
    pod.put(f"{run}/metrics.jsonl", "{}\n")
    pod.put(f"{n}/AMENDMENT_ACK_R10READ_{arm.upper()}_S{seed}.txt", "go\n")
    pod.put(f"{run}/ckpt_ema_21837.pt", b"ckpt")
    pod.put(f"{pod.w}/r8ns/syspy/bin/python3", f"#!/bin/bash\nexec {D8.PY} \"$@\"\n")
    pod.put(f"{pod.w}/r8ns/syspy/verify.py", "print('VERS 1.26.4 2.1.4 x')\n")
    return run


def _dry(pod, arm, step="21837", seed="0"):
    return pod.run("pod_r10_nt.sh", arm, step, "--dry", env={"R10_TSEED": seed})


@need_bash
@pytest.mark.parametrize("arm", ["r10s3h", "r10s3f"])
def test_s3_env_names_the_run_the_outdir_the_md5_list_and_the_go_file_by_training_seed(pod, arm):
    show = "R10_RUNNAME R10RUN R10X R10ACK R10_MD5_FILE R10_TREE_COMMIT R10_TAG R10_S3"
    for seed in ("0", "1"):
        v, out = source_env(pod, arm, show=show, inherit={"R10_TSEED": seed})
        assert v["R10_RUNNAME"] == f"nt-{arm}-s{seed}" and v["R10RUN"] == f"{pod.NTD}/runs/nt-{arm}-s{seed}", out
        assert v["R10X"] == f"{pod.NTD}/r10read/{arm}-s{seed}" and v["R10_MD5_FILE"] == f"r10_md5_{arm}_s{seed}.txt", out
        assert v["R10ACK"].endswith(f"AMENDMENT_ACK_R10READ_{arm.upper()}_S{seed}.txt") and v["R10_S3"] == "1" and v["R10_TREE_COMMIT"] == "", out      # no launch commit pinned: reads refuse by name
    assert source_env(pod, "r10s3h", show="R10RUN", inherit={"R10_TSEED": "0"})[0]["R10RUN"] != source_env(pod, "r10s3h", show="R10RUN", inherit={"R10_TSEED": "1"})[0]["R10RUN"]


@need_bash
@pytest.mark.parametrize("seed", ["", "2", "x", "00"])
def test_RED_s3_env_refuses_without_a_valid_training_seed(pod, seed):
    v, out = source_env(pod, "r10s3h", show="R10RUN", inherit={"R10_TSEED": seed})
    assert "ZZREFUSE_bad_train_seed" in out and not v.get("R10RUN"), out


@need_bash
def test_OFF_the_S2_arms_env_is_what_it_was_and_ignores_a_stray_train_seed(pod):
    for arm in ("r10bev", "r10scr", "r10wps"):
        v, out = source_env(pod, arm, show="R10_RUNNAME R10RUN R10X R10ACK R10_MD5_FILE R10_S3", inherit={"R10_TSEED": "1"})
        assert v["R10_RUNNAME"] == f"nt-{arm}-s0" and v["R10RUN"] == f"{pod.NTD}/runs/nt-{arm}-s0" and v["R10X"] == f"{pod.NTD}/r10read/{arm}", out
        assert v["R10ACK"].endswith(f"AMENDMENT_ACK_R10READ_{arm.upper()}.txt") and v["R10_MD5_FILE"] == f"r10_md5_{arm}.txt" and v["R10_S3"] == "", out


@need_bash
def test_s3_dry_green_run_finished_block_passes_and_unpinned_commit_refuses_by_name(pod):
    _s3_populate(pod)
    rc, out = _dry(pod, "r10s3h")
    for m in ("run_not_done", "run_not_final", "run_no_stop_step", "stop_not_the_read_step", "bad_arm", "bad_train_seed"):
        assert f"ZZREFUSE_{m}" not in out, out
    assert "DRY_WOULD_REFUSE ZZREFUSE_no_arm_tree_commit" in out, out          # S3's launch commit is the MM's to pin (D8): the read cannot open before
    assert "ZZDRY_END" in out


@need_bash
@pytest.mark.parametrize("kw,marker", [
    (dict(final=24956), "run_not_final"),                                               # the S2 value is not this run's registered stop
    (dict(final=21836), "run_not_final"),
    (dict(argv=["--steps", "24956"]), "run_no_stop_step"),
    (dict(argv=["--steps", "24956", "--stop-at-step", "1", "--stop-at-step", "2"]), "run_no_stop_step"),
    (dict(stop=20000), "stop_not_the_read_step"),                                       # the run's own stop is not the read step
])
def test_RED_s3_dry_lists_each_run_finished_refusal_by_name(pod, kw, marker):
    _s3_populate(pod, **kw)
    rc, out = _dry(pod, "r10s3h")
    assert f"DRY_WOULD_REFUSE ZZREFUSE_{marker}" in out, out


@need_bash
def test_s3_stop_k_is_read_from_the_runs_argv_not_typed(pod):
    _s3_populate(pod, stop=20000)
    rc, out = pod.run("pod_r10_nt.sh", "r10s3h", "21837", "--dry", env={"R10_TSEED": "0"})
    assert "ZZREFUSE_run_not_final" not in out and "DRY_WOULD_REFUSE ZZREFUSE_stop_not_the_read_step" in out, out     # 20,000 is consistent with its own summary; only the read-step link fails


@need_bash
def test_OFF_s2_finished_check_is_still_final_step_24956_exactly(pod):
    pod.populate(arm="r10scr", eq="pass")
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837", "--dry")
    assert "ZZREFUSE_run_not_final" not in out and "ZZREFUSE_no_stop" not in out, out
    run = f"{pod.NTD}/runs/nt-r10scr-s0"
    pod.put(f"{run}/summary.json", '{"done": true, "final_step": 21837}\n')       # an S3-style stop on an S2 arm: still refused
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837", "--dry")
    assert "DRY_WOULD_REFUSE ZZREFUSE_run_not_final" in out, out
    rc, out = pod.run("pod_r10_nt.sh", "r10bev", "21837", "--dry", env={"R10_TSEED": "0"})
    assert "ZZREFUSE_bad_arm" not in out


@need_bash
def test_RED_unknown_arm_still_refuses_bad_arm(pod):
    rc, out = pod.run("pod_r10_nt.sh", "r10s3x", "21837", "--dry")
    assert rc == 9 and "ZZREFUSE_bad_arm" in out


def test_s3_pod_edits_are_LF_and_text_pinned():
    kit = D8.KIT
    for f in ("pod/r10_env.sh", "pod/pod_r10_nt.sh"):
        raw = open(os.path.join(kit, f), "rb").read()
        assert b"\r\n" not in raw
    t = open(os.path.join(kit, "pod", "pod_r10_nt.sh"), encoding="utf-8").read()
    assert re.search(r"\"final_step\": \*24956", t) and "R10_S3" in t and "ZZREFUSE_run_no_stop_step" in t and "ZZREFUSE_stop_not_the_read_step" in t
