"""r10s3_thor_modes.sh against a stand-in launch tree: what reaches the kit (env + arguments), and every refusal before the kit is called."""
import json, os, shutil, subprocess, sys
from pathlib import Path

import pytest

SH = Path(__file__).resolve().parents[1] / "r10s3_thor_modes.sh"; C = "a1" * 20; C12 = C[:12]; H, F = "nt-r10s3h-s0", "nt-r10s3f-s0"
BASH = shutil.which("bash") or "bash"
if os.name == "nt" and "system32" in BASH.lower():
    BASH = r"C:\Program Files\Git\bin\bash.exe"
KIT = '#!/bin/bash\necho "KIT-CALLED $*"\nfor v in CODE COMMIT A1X_TOOLS MIN_FREE_G R10S3_STR_LABELS R10S3_STR_LABELS_MD5 R10S3_HIER_CONST R10S3_HIER_CONST_MD5 R10S3_FILL_R10_BEV_LABELS R10S3_FILL_R10_BEV_LABELS_MD5; do echo "$v=${!v:-}"; done\n'
px = lambda x: str(x).replace("\\", "/")


def tree(nt, adm=("r10bev",), s="5" * 32, k="6" * 32, cap="10.5"):
    d = nt / f"launch_tree_r10s3_{C12}/stack/scripts"; d.mkdir(parents=True, exist_ok=True); (d / "r10s3_prelaunch.sh").write_text(KIT, encoding="utf-8", newline="\n")
    (d / "launch_gate.py").write_text(f"R10S3_ADMITTED_S2 = {adm!r}\n_R10S3_STR_LABELS_MD5 = {s!r}\n_R10S3_HIER_CONST_MD5 = {k!r}\n_R10S3_COST_CAP = {cap!r}\nR10B_LABELS_MD5 = {'7' * 32!r}\n", encoding="utf-8")
    t = nt / "a1x_tools_bde8fb192c0c"; t.mkdir(exist_ok=True); (t / "a1x_stage.sh").write_text("x", encoding="utf-8"); (t / "a1x_r2_check.py").write_text("x", encoding="utf-8")


def approve(nt, who, name="20261214", **kw):
    (nt / f"pi_cost_approval_{who}_{name}.json").write_text(json.dumps({"max_s_per_step": 10.5, "pi_verbatim": "yes", "date": "2026-12-14", "arm": who, **kw}), encoding="utf-8")


def run(nt, arm, mode):
    e = dict(os.environ, R10S3_NT=px(nt), R10S3_PYTHON=px(sys.executable)); r = subprocess.run([BASH, px(SH), C, arm, mode], capture_output=True, text=True, encoding="utf-8", errors="replace", env=e, timeout=60); return r.returncode, r.stdout + r.stderr


def test_the_env_comes_from_the_launch_tree_and_the_tools_folder_is_the_one_that_exists(tmp_path):
    tree(tmp_path); rc, o = run(tmp_path, H, "drybind"); n = px(tmp_path); assert rc == 0, o
    assert f"KIT-CALLED --dry-run bind --arm {H} --code {n}/launch_tree_r10s3_{C12} --commit {C} --out-root {n}" in o
    for w in (f"A1X_TOOLS={n}/a1x_tools_bde8fb192c0c", "R10S3_STR_LABELS_MD5=" + "5" * 32, "R10S3_HIER_CONST_MD5=" + "6" * 32, f"R10S3_STR_LABELS={n}/labels/r10_s3/r10_str_navtrain_v1.zip", f"R10S3_HIER_CONST={n}/labels/r10_s3/r10_hier_const.json",
              f"R10S3_FILL_R10_BEV_LABELS={n}/labels/r10_bev/r10_bev_navtrain.npz", "R10S3_FILL_R10_BEV_LABELS_MD5=" + "7" * 32, "MIN_FREE_G=20"): assert w in o, w
    tree(tmp_path, adm=()); rc, o = run(tmp_path, H, "bind"); assert rc == 0 and "admitted=none" in o and "R10S3_FILL_R10_BEV_LABELS=\n" in o and "--dry-run" not in o


@pytest.mark.parametrize("kw,want", [(dict(s=None), "md5 is still open"), (dict(k=None), "md5 is still open"), (dict(adm=None), "still open")])
def test_an_open_value_refuses_every_mode(tmp_path, kw, want):
    tree(tmp_path, **kw); approve(tmp_path, H)
    for m in ("drybind", "gate", "fire"): rc, o = run(tmp_path, H, m); assert rc == 10 and want in o and "KIT-CALLED" not in o and "ZZNTPRELAUNCH-REFUSEDZZ" in o


@pytest.mark.parametrize("mode", ["drygate", "gate", "dryfire", "fire"])
def test_no_gate_and_no_fire_without_the_PIs_approval_for_THIS_arm(tmp_path, mode):
    tree(tmp_path); no = lambda want: (lambda r: (r[0] == 10 and want in r[1] and "KIT-CALLED" not in r[1]) or pytest.fail(r[1]))(run(tmp_path, H, mode))
    no("0 approval files"); approve(tmp_path, F); no("0 approval files"); f = tmp_path / f"pi_cost_approval_{H}_20261214.json"
    for bad in (dict(arm=F), dict(pi_verbatim=" "), dict(max_s_per_step=13.0)): approve(tmp_path, H, **bad); no("not this arm's approval")
    approve(tmp_path, H); rc, o = run(tmp_path, H, mode); assert rc == 0 and "KIT-CALLED" in o
    if "gate" in mode: assert f"--pi-cost-approval {px(f)}" in o and f"--suite-verdict {px(tmp_path)}/suite_{C12}/suite_bound.json" in o and f"--devbox-evidence {px(tmp_path)}/devbox_evidence_{C12}_{H}" in o
    approve(tmp_path, H, name="20261215"); no("2 approval files")


def test_R10F_fires_only_after_its_release(tmp_path):
    tree(tmp_path); approve(tmp_path, F); assert run(tmp_path, F, "gate")[0] == 0
    for m in ("dryfire", "fire"): rc, o = run(tmp_path, F, m); assert rc == 10 and "not released" in o and "KIT-CALLED" not in o
    (tmp_path / f"R10S3F_RELEASED_{C12}.txt").write_text("H s0 mechanism read: stop rule not fired", encoding="utf-8"); assert run(tmp_path, F, "fire")[0] == 0


def test_other_arms_modes_and_a_missing_tools_folder_refuse(tmp_path):
    tree(tmp_path); assert run(tmp_path, "nt-r10bev-s0", "bind")[0] == 10 and run(tmp_path, H, "nope")[0] == 10
    shutil.rmtree(tmp_path / "a1x_tools_bde8fb192c0c"); rc, o = run(tmp_path, H, "bind"); assert rc == 10 and "missing" in o


def _proc(root, **procs):
    for pid, argv in procs.items(): d = root / pid.strip("p"); d.mkdir(parents=True); (d / "cmdline").write_bytes(b"".join(a.encode() + b"\0" for a in argv))


def _queues(tmp_path):
    e = dict(os.environ, R10S3_NT=px(tmp_path), R10S3_PROC=px(tmp_path / "proc")); r = subprocess.run([BASH, px(SH), C, H, "queues"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=e, timeout=60); return r.returncode, r.stdout.strip()


def test_queues_sees_each_armed_queue_by_its_file_name_and_nothing_else(tmp_path):
    _proc(tmp_path / "proc", p1=("bash", "/nt/kit/other.sh"), p2=("bash", "-c", "ps | grep thor_run_queue.sh; echo"), p3=("python", "refc_v3_train.py")); assert _queues(tmp_path) == (0, "ZZR10S3QUEUES-NONE")
    _proc(tmp_path / "proc", p4=("bash", "/nt/thor_kit2/thor_run_queue2.sh"), p5=("bash", "/nt/r10rl_kit/thor_r10rl_stage0.sh"), p6=("bash", "/nt/thor_kit2/thor_run_queue2.sh"))
    assert _queues(tmp_path) == (0, "ZZR10S3QUEUES-ALIVE thor_r10rl_stage0.sh thor_run_queue2.sh")


def test_the_driver_asks_for_the_queues_before_it_starts_the_suite():
    s = (SH.parent / "r10s3_launch_driver.sh").read_text(encoding="utf-8"); a, b, c = s.index("$ARM queues"), s.index("ZZR10S3QUEUES-NONE ] || die"), s.index('bash "$KIT/r10s3_thor_suite.sh"'); assert a < b < c
