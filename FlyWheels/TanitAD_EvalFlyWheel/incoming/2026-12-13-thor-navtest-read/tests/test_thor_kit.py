"""The Thor kit's structure: derivation, unchanged copies, syntax, the queue rules, the dry run, the go-file rule. Every guard has a RED arm (a deliberate regression that must make it fail)."""
import hashlib
import os
import re
import shutil
import subprocess

import pytest

import build_thor_scripts as B
from conftest import A1, BASH, CODE, KIT, R10, THOR

SH = sorted(f for f in os.listdir(THOR) if f.endswith(".sh")) + ["x2x3/x2x3_env.sh"]


def blob(path):
    d = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()


def run(args, env=None, cwd=None, timeout=120):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=e, cwd=cwd, timeout=timeout)


# ---- derivation --------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_derived_files_are_exactly_a_rebuild():
    assert B.build(R10)
    for name, text in B.build(R10).items():
        assert open(os.path.join(KIT, name), "rb").read() == text.encode("utf-8"), name


def test_RED_a_hand_edit_of_a_derived_file_is_caught(tmp_path):
    for name in B.build(R10):
        os.makedirs(os.path.dirname(tmp_path / name), exist_ok=True)
        shutil.copy(os.path.join(KIT, name), tmp_path / name)
    assert B.main(["--r10-dir", R10, "--out", str(tmp_path), "--check"]) == 0
    p = tmp_path / "thor" / "thor_common.sh"
    p.write_bytes(p.read_bytes().replace(b"/usr/bin/python3", b"/usr/local/bin/python3"))
    assert B.main(["--r10-dir", R10, "--out", str(tmp_path), "--check"]) == 1


def test_RED_a_moved_source_aborts_the_build(tmp_path):
    shutil.copytree(os.path.join(R10, "pod"), tmp_path / "pod")
    p = tmp_path / "pod" / "pod_common_r10.sh"
    p.write_bytes(p.read_bytes().replace(b"export PATH=/workspace/r8ns/syspy/bin:$PATH\n", b""))
    with pytest.raises(SystemExit):
        B.build(str(tmp_path))


def test_unchanged_copies_keep_the_source_blob():
    pairs = {os.path.join(THOR, "x2x3", "x2x3_env.sh"): os.path.join(A1, "code", "x2x3_env.sh"),
             os.path.join(THOR, "r10_reach.py"): os.path.join(R10, "code", "r10_reach.py"),
             os.path.join(THOR, "eq_a1xc.py"): os.path.join(R10, "code", "eq_a1xc.py")}
    for mine, src in pairs.items():
        assert blob(mine) == blob(src), mine


def test_RED_blob_compare_sees_a_changed_byte(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(open(os.path.join(THOR, "eq_a1xc.py"), "rb").read() + b" ")
    assert blob(str(p)) != blob(os.path.join(THOR, "eq_a1xc.py"))


# ---- shell syntax, line endings, reserved names -----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f", SH)
def test_bash_syntax_and_lf(f):
    p = os.path.join(THOR, f)
    assert b"\r" not in open(p, "rb").read(), f
    assert run([BASH, "-n", p]).returncode == 0, f


def test_RED_syntax_check_sees_a_broken_script(tmp_path):
    p = tmp_path / "bad.sh"
    p.write_text("if [ 1 = 1 ]; then\n", encoding="utf-8")
    assert run([BASH, "-n", str(p)]).returncode != 0


def test_no_reserved_names_and_short_paths():
    for root, _d, files in os.walk(KIT):
        for f in files:
            assert f.split(".")[0].lower() not in ("aux", "con", "prn", "nul"), f
            rel = os.path.relpath(os.path.join(root, f), os.path.join(KIT, "..", "..", "..", "..")).replace("\\", "/")
            assert len(rel) <= 200, rel


# ---- pins ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_pins_agree_with_the_pod_kit_and_the_blob_lists():
    env = open(os.path.join(THOR, "thor_env.sh"), encoding="utf-8").read()
    pod = open(os.path.join(R10, "pod", "r10_env.sh"), encoding="utf-8").read()
    assert "r10wps) THOR_TREE_COMMIT=36e701cab85228089498b9144ef71db712fdc3e2" in env and "r10wps) R10_TREE_COMMIT=36e701cab85228089498b9144ef71db712fdc3e2" in pod
    assert "r10bev) THOR_TREE_COMMIT=3201be5ce2566fd461209108a3fd2e31f9c90457" in env
    for arm, n in (("r10bev", 2416), ("r10wps", 2385)):
        rows = [ln.split() for ln in open(os.path.join(THOR, "blobs", f"{arm}_tree_blobs.tsv"), encoding="utf-8").read().splitlines()]
        assert len(rows) == n and all(re.fullmatch(r"[0-9a-f]{40}", r[0]) for r in rows) and len({r[1] for r in rows}) == n


# ---- the go file is never written by any script of this kit -----------------------------------------------------------------------------------------------------------------
GO_WRITE = re.compile(r"(>>?\s*\"?\$\{?(THOR_ACK|THOR_ACK_[A-Z0-9]+)\b|>>?\s*\"?[^\s]*AMENDMENT_ACK|tee\s+[^|;]*(THOR_ACK|AMENDMENT_ACK)|(cp|mv|touch|install|dd|sed -i)\s[^;|]*(THOR_ACK|AMENDMENT_ACK))")


def writes_a_go(text):
    return [ln for ln in text.splitlines() if not ln.lstrip().startswith("#") and GO_WRITE.search(ln)]


@pytest.mark.parametrize("f", [x for x in SH if x != "x2x3/x2x3_env.sh"])
def test_no_script_writes_a_go_file(f):
    assert writes_a_go(open(os.path.join(THOR, f), encoding="utf-8").read()) == []


def test_RED_the_go_scan_sees_a_write():
    for bad in ('echo ok > $THOR_ACK', 'echo ok >> "$THOR_ACK_R10BEV"', 'touch /home/nvidia/r8ns/nt/AMENDMENT_ACK_THOR_R10BEV.txt', 'echo x | tee $THOR_ACK'):
        assert writes_a_go(bad), bad


def test_the_go_is_only_ever_tested_for_non_empty():
    for f in ("thor_a1xc_nt.sh", "thor_r10_nt.sh", "thor_common.sh"):
        assert re.search(r"\[ -s \$THOR_ACK \]", open(os.path.join(THOR, f), encoding="utf-8").read()), f


# ---- the queue rules (thor_queue.sh) on a FAKE /proc ------------------------------------------------------------------------------------------------------------------------
QDRV = r'''
set -u
DRY=${DRY:-0}; WOULD=0
refuse() { if [ $DRY = 1 ]; then echo "DRY_WOULD_REFUSE $1 $2"; return 0; fi; echo "$1 $2"; exit "${3:-9}"; }
THOR_TRAINER_PATTERNS="refc_v3_train.py v8f_mini_train.py refcv8_train.py sup_refcv7.sh supervise_run.sh"
THOR_CHAIN_PATTERNS="r10s3_wp10_chain.sh r10s3_hier_aux_chain.sh r10s3_e5_chain.sh"
. "$1"
$2
echo "END rc=$?"
'''


def fake_proc(root, procs):
    for pid, argv in procs.items():
        d = root / str(pid)
        d.mkdir(parents=True)
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    return root


def q(tmp_path, procs, func, dry=0, env=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    root = fake_proc(tmp_path / "proc", procs)
    drv = tmp_path / "drv.sh"
    drv.write_text(QDRV, encoding="utf-8", newline="\n")
    e = {"PROC_ROOT": str(root).replace("\\", "/"), "DRY": str(dry), "THOR_QUEUE_POLL_S": "0", "THOR_QUEUE_MAX_S": "0"}
    e.update(env or {})
    return run([BASH, str(drv).replace("\\", "/"), os.path.join(THOR, "thor_queue.sh").replace("\\", "/"), func], env=e)


TRAIN = {2894973: ["bash", "/home/nvidia/r8ns/nt/launch_tree/stack/ops/sup_refcv7.sh", "nt-r10bev-s0", "/x/runs.d"],
         2895018: ["/home/nvidia/venvs/tanitad-train/bin/python", "/home/nvidia/r8ns/nt/launch_tree/stack/scripts/refc_v3_train.py", "--arm", "hier"]}
CHAINS = {2897799: ["bash", "./r10s3_wp10_chain.sh", "RUN"], 2897801: ["bash", "./r10s3_hier_aux_chain.sh", "RUN"], 2897803: ["bash", "./r10s3_e5_chain.sh", "RUN"]}


def test_a_running_trainer_is_the_refusal(tmp_path):
    r = q(tmp_path, TRAIN, "tq_trainer_check")
    assert "ZZREFUSE_trainer_running 2894973:sup_refcv7.sh" in r.stdout and "END" not in r.stdout and r.returncode == 14


def test_RED_no_trainer_no_refusal(tmp_path):
    r = q(tmp_path, {1: ["bash", "-lc", "ls"], 2: ["/usr/bin/python3", "x.py"]}, "tq_trainer_check")
    assert "ZZREFUSE" not in r.stdout and "END rc=0" in r.stdout


def test_RED_substring_and_one_token_shell_strings_do_not_match(tmp_path):
    procs = {1: ["bash", "-c", "echo sup_refcv7.sh refc_v3_train.py"], 2: ["ssh", "host", "pgrep -f refc_v3_train.py"], 3: ["vim", "/x/refc_v3_train.py.bak"], 4: ["bash", "/x/my_sup_refcv7.sh"]}
    r = q(tmp_path, procs, "tq_trainer_check")
    assert "ZZREFUSE" not in r.stdout, r.stdout


def test_dry_prints_the_trainer_refusal_and_goes_on(tmp_path):
    r = q(tmp_path, TRAIN, "tq_trainer_check", dry=1)
    assert "DRY_WOULD_REFUSE ZZREFUSE_trainer_running" in r.stdout and "END rc=0" in r.stdout


def test_chains_are_a_wait_not_a_refusal_in_dry(tmp_path):
    r = q(tmp_path, CHAINS, "tq_queue_chains", dry=1)
    assert "DRY_QUEUE chains alive: 2897799:r10s3_wp10_chain.sh 2897801:r10s3_hier_aux_chain.sh 2897803:r10s3_e5_chain.sh" in r.stdout and "WOULD_REFUSE" not in r.stdout


def test_live_chains_wait_then_time_out_with_a_named_refusal(tmp_path):
    r = q(tmp_path, CHAINS, "tq_queue_chains", dry=0)
    assert "ZZREFUSE_queue_timeout" in r.stdout and r.returncode == 12


def test_RED_no_chain_nothing_to_wait_for(tmp_path):
    r = q(tmp_path, {1: ["bash", "x.sh"]}, "tq_queue_chains")
    assert "INFO queue: no r10s3 chain alive" in r.stdout and "END rc=0" in r.stdout


def test_the_mm_can_choose_to_read_before_the_chains(tmp_path):
    r = q(tmp_path, CHAINS, "tq_queue_chains", env={"THOR_READ_WAIT_CHAINS": "0"})
    assert "NOT waiting" in r.stdout and "END rc=0" in r.stdout


def test_a_planned_dependency_is_not_a_refusal_only_under_the_queue_dry(tmp_path):
    ok = q(tmp_path, {}, "tq_dep ZZREFUSE_x detail", dry=1, env={"THOR_QUEUE_DRY": "1"})
    assert "DRY_DEP_PLANNED ZZREFUSE_x" in ok.stdout and "WOULD_REFUSE" not in ok.stdout
    standalone = q(tmp_path / "b", {}, "tq_dep ZZREFUSE_x detail", dry=1)
    assert "DRY_WOULD_REFUSE ZZREFUSE_x" in standalone.stdout
    live = q(tmp_path / "c", {}, "tq_dep ZZREFUSE_x detail", dry=0, env={"THOR_QUEUE_DRY": "1"})
    assert live.returncode == 10 and "ZZREFUSE_x" in live.stdout


def test_trainer_and_chain_patterns_are_the_ones_on_thor():
    env = open(os.path.join(THOR, "thor_env.sh"), encoding="utf-8").read()
    for p in ("refc_v3_train.py", "sup_refcv7.sh", "r10s3_wp10_chain.sh", "r10s3_hier_aux_chain.sh", "r10s3_e5_chain.sh"):
        assert p in env


# ---- the dry run as the scripts run it (no Thor paths exist on this box: it must still print every refusal, write nothing, end ZZDRY_END) ---------------------------------------
@pytest.mark.parametrize("cmd,end", [(["thor_a1xc_nt.sh", "--dry"], "ZZDRY_END would_refuse="), (["thor_r10_eq.sh", "r10bev", "--dry"], "ZZDRY_END would_refuse="),
                                      (["thor_r10_nt.sh", "r10bev", "--dry"], "ZZDRY_END would_refuse="), (["thor_r10_nt.sh", "r10wps", "--dry"], "ZZDRY_END would_refuse=")])
def test_dry_runs_end_in_the_marker_and_never_create_the_output_dir(cmd, end):
    r = run([BASH, os.path.join(THOR, cmd[0]).replace("\\", "/")] + cmd[1:], env={"THOR_KIT": THOR.replace("\\", "/")})
    assert end in r.stdout, r.stdout[-800:] + r.stderr[-400:]
    assert ("DRY_WOULD_REFUSE ZZREFUSE_no_go_ack" in r.stdout) == (cmd[0] != "thor_r10_eq.sh")      # the EQ control (SMOKE20, validation only) needs no go; every real read does
    assert not os.path.exists("/home/nvidia/r8ns/nt/thor_read") and not os.path.exists("C:/home/nvidia/r8ns/nt/thor_read")


def test_the_bad_arm_and_the_bad_job_refuse():
    r = run([BASH, os.path.join(THOR, "thor_r10_nt.sh").replace("\\", "/"), "r10scr", "--dry"], env={"THOR_KIT": THOR.replace("\\", "/")})
    assert "ZZREFUSE_bad_arm" in r.stdout and r.returncode == 9
    r = run([BASH, "-c", f'THOR_JOB=nope; . "{THOR.replace(chr(92), "/")}/thor_env.sh"'], env={"THOR_KIT": THOR.replace("\\", "/")})
    assert "ZZREFUSE_bad_job" in r.stdout
