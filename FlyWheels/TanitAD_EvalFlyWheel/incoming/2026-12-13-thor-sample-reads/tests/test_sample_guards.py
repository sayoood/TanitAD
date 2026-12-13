"""The runners' own guards, exercised on a FAKE THOR ROOT (conftest.fake). Every refusal of the four runners (thor_xtac.sh incl. its --roll sub-command, thor_scrrw_dump.sh, roll_scr.sh,
thor_prep2.sh, thor_run_queue2.sh) has a test whose id carries the refusal's name; code/mutate_refusals.py deletes each refusal once and requires that test to go RED.
DRY tests: full state -> NO refusal at all (the apt-python check is switched off in the fake copy); one broken input -> its refusal by name.  LIVE tests: the go stops the run first; the live-only refusals."""
import hashlib
import os
import shutil

import pytest

import conftest as C
from conftest import run, wr

XT, SR, Q2 = "thor_xtac.sh", "thor_scrrw_dump.sh", "thor_run_queue2.sh"


def live_refusals(out):
    return [x.split()[0] for x in out.splitlines() if x.startswith("ZZREFUSE_")]


def P(fake, *rel):
    return fake.joinpath("r8ns", *rel)


NTD = ("nt",)
INPUTS_XT = [("nt", "runs", "nt-a1-s0", "ckpt_ema_12478.pt"), ("navtrain", "NAVTRAIN_SAMPLE_TOKENS.json"), ("navtrain", "inputs", "navtrain_sample_inputs.json.gz")]
KITFILES_XT = ["xtac/navsim_bars8.py", "xtac/code/tac_probe.py", "xtac/code/build_xtac_gt.py", "xtac/code/xtac_read.py", "xtac/paired_families_navsim.py", "x2x3/x3_identity_check.py"]
INPUTS_SR = [("nt", "runs", "nt-r10scr-s0", "ckpt_ema_21837.pt"), ("navtrain", "NAVTRAIN_SAMPLE_TOKENS.json"), ("navtrain", "inputs", "navtrain_sample_inputs.json.gz"),
             ("code", "tree", "taniteval", "taniteval", "bench", "navsim", "bridge.py"), ("code", "tree", "taniteval", "adapters", "navsim_ci.py")]
KITFILES_SR = ["scrrw/fan_dump_scr.py", "scrrw/scr_core.py", "scrrw/roll_scr.sh", "x2x3/x3_identity_check.py"]


def test_the_full_state_trips_no_refusal_at_all(fake):
    for s in (XT, SR):
        r = run(fake, s, "--dry")
        assert "ZZDRY_END would_refuse=0" in r.stdout and C.refusals(r.stdout) == [], (s, C.refusals(r.stdout), r.stdout[-300:])
    r = run(fake, Q2, "--dry")
    assert "ZZTHORQ2_DRY_END would_refuse_total=0" in r.stdout, r.stdout[-300:]


def _kill_ack(f): P(f, "nt", "AMENDMENT_ACK_THOR_XTAC.txt").unlink()
def _kill_go(f): P(f, "nt", "GO_SCRRW.txt").unlink()
def _unseal_xt(f): wr(str(f / "kit" / "xtac" / "PREREG_XTAC.sha256.txt"), "0" * 64 + "  PREREG_XTAC.md\n")
def _unseal_sr(f): wr(str(f / "kit" / "scrrw" / "PREREG_SCR_REWEIGHT.sha256.txt"), "0" * 64 + "  PREREG_SCR_REWEIGHT.md\n")
def _unblend(f): C.sub(f / "kit" / "thor_env.sh", "export TANITAD_R10_EVAL_RANK=blended", "export TANITAD_R10_EVAL_RANK=heads")
def _rm_refe(f): shutil.rmtree(P(f, "nt", "r10_code"))
def _bad_pdm(f): wr(str(P(f, "nt", "r10_code", "navsim_pdm_targets.py")), "edited\n")
def _bad_dac(f): wr(str(P(f, "nt", "r10_code", "navsim_dac.py")), "edited\n")
def _bad_fh(f): wr(str(f / "kit" / "scrrw" / "fan_headroom.py"), "# edited scoring path\n")
def _bad_tree_file(f): wr(str(f / "r8ns" / "code" / f"tree_r10_r10scr_{C.C12}_attr" / "stack" / "tanitad" / "x.py"), "edited\n")
def _extra_tree_file(f): wr(str(f / "r8ns" / "code" / f"tree_r10_r10scr_{C.C12}_attr" / "stack" / "tanitad" / "extra.py"), "extra\n")
def _no_tree_file(f): (f / "r8ns" / "code" / f"tree_r10_r10scr_{C.C12}_attr" / "stack" / "tanitad" / "x.py").unlink()
def _pin_moved(f): wr(str(P(f, "nt", "runs.d", "nt-r10scr-s0.env")), "export COMMIT=" + "1" * 40 + "\n")
def _no_list(f): (f / "kit" / "blobs" / "scrrw_attr_tree_sha256.tsv").unlink()
def _no_mcache(f): shutil.rmtree(P(f, "navtrain", "nsexp", "r8sel_navtrain", "metric_cache_navtrain_sample"))
def _batt_differs(f): wr(str(f / "r8ns" / "code" / f"batt_r10_r10scr_{C.C12}" / "refcv8_eval_remap_devbox.json"), "different\n")


def _rm(*rel): return lambda f: P(f, *rel).unlink()
def _rmk(rel): return lambda f: (f / "kit" / rel).unlink()


BREAK_DRY = (
    [(XT, "ZZREFUSE_no_go_ack", _kill_ack, {}), (XT, "ZZREFUSE_prereg_not_sealed", _unseal_xt, {}), (XT, "ZZREFUSE_disk_lt15G", lambda f: None, {"STUB_DF": "14"})]
    + [(XT, "ZZREFUSE_missing_input", _rm(*r), {}) for r in INPUTS_XT] + [(XT, "ZZREFUSE_missing_input", _rmk(k), {}) for k in KITFILES_XT]
    + [(SR, "ZZREFUSE_no_go", _kill_go, {}), (SR, "ZZREFUSE_card_not_sealed", _unseal_sr, {}), (SR, "ZZREFUSE_eval_rank_not_blended", _unblend, {}),
       (SR, "ZZREFUSE_missing_refe_dir", _rm_refe, {}), (SR, "ZZREFUSE_refe_blob_changed", _bad_pdm, {}), (SR, "ZZREFUSE_refe_blob_changed", _bad_dac, {}),
       (SR, "ZZREFUSE_scoring_path_changed", _bad_fh, {}), (SR, "ZZREFUSE_attr_tree_sha256", _bad_tree_file, {}), (SR, "ZZREFUSE_attr_tree_sha256", _no_tree_file, {}),
       (SR, "ZZREFUSE_attr_tree_sha256", _no_list, {}), (SR, "ZZREFUSE_attr_tree_extra_files", _extra_tree_file, {}), (SR, "ZZREFUSE_arm_tree_pin", _pin_moved, {}),
       (SR, "ZZREFUSE_arm_batt", _batt_differs, {}), (SR, "ZZREFUSE_disk_lt15G", lambda f: None, {"STUB_DF": "14"}), (SR, "ZZREFUSE_navsim_v11_not_importable", lambda f: wr(str(f / "navpy.sh"), "#!/bin/bash\nexit 1\n"), {})]
    + [(SR, "ZZREFUSE_missing_input", _rm(*r), {}) for r in INPUTS_SR] + [(SR, "ZZREFUSE_missing_input", _rmk(k), {}) for k in KITFILES_SR]
    + [(SR, "ZZREFUSE_missing_input", _no_mcache, {})]
)


@pytest.mark.parametrize("script,marker,breaker,env", BREAK_DRY, ids=[f"{m}-{i}" for i, (s, m, b, e) in enumerate(BREAK_DRY)])
def test_RED_each_broken_input_is_refused_by_its_own_name(fake, script, marker, breaker, env):
    breaker(fake)
    r = run(fake, script, "--dry", env_extra=env)
    assert marker in C.refusals(r.stdout), (marker, C.refusals(r.stdout), r.stdout[-300:])


def test_ZZREFUSE_a_second_input_is_missing_when_the_sample_tokens_are_gone_for_both_runners(fake):
    P(fake, "navtrain", "NAVTRAIN_SAMPLE_TOKENS.json").unlink()
    for s in (XT, SR):
        assert C.refusals(run(fake, s, "--dry").stdout).count("ZZREFUSE_missing_input") >= 1


# ---- the trainer / chain / queue rules (thor_queue.sh, UNCHANGED, as the runners and the queue use it) -----------------------------------------------------------------------------
def proc(fake, pid, *toks):
    wr(str(fake / "proc" / str(pid) / "cmdline"), b"\0".join(t.encode() for t in toks) + b"\0")


@pytest.mark.parametrize("script", [XT, SR], ids=["xtac", "scrrw"])
def test_ZZREFUSE_trainer_running_in_each_runner(fake, script):
    proc(fake, 4242, "/home/nvidia/venvs/tanitad-train/bin/python", "/x/launch_tree/stack/scripts/refc_v3_train.py", "--arm", "hier")
    r = run(fake, script, "--dry")
    assert "ZZREFUSE_trainer_running" in C.refusals(r.stdout)
    r = run(fake, script)       # LIVE: refused with the named marker, exit 14, nothing created
    assert live_refusals(r.stdout) == ["ZZREFUSE_trainer_running"] and r.returncode == 14 and not (fake / "r8ns" / "nt" / "thor_read").exists(), r.stdout[-300:]


@pytest.mark.parametrize("script,args,ack", [(XT, (), "AMENDMENT_ACK_THOR_XTAC.txt"), (SR, (), "GO_SCRRW.txt")], ids=["xtac", "scrrw"])
def test_RED_a_LIVE_run_without_the_go_stops_at_the_go_before_anything_else(fake, script, args, ack):
    P(fake, "nt", ack).unlink()
    r = run(fake, script)
    refusals = live_refusals(r.stdout)
    assert len(refusals) == 1 and refusals[0] in ("ZZREFUSE_no_go_ack", "ZZREFUSE_no_go") and r.returncode == 10, (refusals, r.returncode, r.stdout[-300:])
    assert not (fake / "r8ns" / "nt" / "thor_read").exists()


@pytest.mark.parametrize("script,ack", [(XT, "AMENDMENT_ACK_THOR_XTAC.txt"), (SR, "GO_SCRRW.txt")], ids=["xtac", "scrrw"])
def test_an_empty_go_file_is_not_a_go(fake, script, ack):
    wr(str(P(fake, "nt", ack)), "")
    r = run(fake, script)
    assert live_refusals(r.stdout) and live_refusals(r.stdout)[0].startswith("ZZREFUSE_no_go") and r.returncode == 10


# ---- LIVE refusals past the go (stubbed python / flock / df, fake ckpt = b"x\n") ----------------------------------------------------------------------------------------------------
def test_ZZREFUSE_ckpt_md5_xtac_live(fake):
    wr(str(P(fake, "nt", "runs", "nt-a1-s0", "ckpt_ema_12478.pt")), "not the pinned bytes\n")
    r = run(fake, XT)
    assert live_refusals(r.stdout) == ["ZZREFUSE_ckpt_md5"] and r.returncode == 12, r.stdout[-300:]


def test_ZZREFUSE_ckpt_md5_scrrw_live(fake):
    wr(str(P(fake, "nt", "runs", "nt-r10scr-s0", "ckpt_ema_21837.pt")), "not the pinned bytes\n")
    r = run(fake, SR)
    assert live_refusals(r.stdout) == ["ZZREFUSE_ckpt_md5"] and r.returncode == 12, r.stdout[-300:]


def test_ZZREFUSE_md5_not_in_list_when_the_list_cannot_be_written(fake):
    os.makedirs(P(fake, "nt", "thor_read", "scrrw", "thor_md5_scrrw.txt"))      # a DIRECTORY where the list must be written: the write cannot land, the read-back finds no list
    r = run(fake, SR)
    assert live_refusals(r.stdout) == ["ZZREFUSE_md5_not_in_list"] and r.returncode == 12, r.stdout[-300:]


def test_the_scrrw_md5_list_is_written_on_this_disk(fake):
    r = run(fake, SR, env_extra={"STUB_REACH": "FAIL"})
    lst = P(fake, "nt", "thor_read", "scrrw", "thor_md5_scrrw.txt").read_text()
    assert hashlib.md5(b"x\n").hexdigest() in lst and "ZZTHORMD5_OK" in r.stdout


def test_ZZREFUSE_lever_unreachable_live(fake):
    r = run(fake, SR, env_extra={"STUB_REACH": "FAIL"})
    assert live_refusals(r.stdout) == ["ZZREFUSE_lever_unreachable"] and r.returncode == 10, r.stdout[-400:]


def test_ZZREFUSE_attr_records_not_pass_live(fake):
    r = run(fake, SR, env_extra={"STUB_REACH_ATTR": "FAIL"})
    assert live_refusals(r.stdout) == ["ZZREFUSE_attr_records_not_pass"] and r.returncode == 10, r.stdout[-400:]


def test_a_live_scrrw_run_passes_lever_unreachable_and_the_prep_and_reaches_the_smoke_roll(fake):
    r = run(fake, SR)
    assert live_refusals(r.stdout) == [] and "ZZATTRTREE_OK" in r.stdout and "ZZTHORMD5_OK" in r.stdout, r.stdout[-500:]
    assert (fake / "r8ns" / "nt" / "thor_read" / "scrrw" / "attr_records" / "r10_reach.json").exists()
    assert "ZZFAIL_scr_identity" in r.stdout or "ZZSCRID_PASS" in r.stdout          # the stub python cannot print the identity marker: the run STOPS there, after every refusal check


# ---- the roll scripts, live, through a stub flock and a stub python -------------------------------------------------------------------------------------------------------------------
TOKF = "toks.json"


def roll_scr(fake, *a, env=None, dump="on", ckpt=None):
    ck = ckpt or P(fake, "nt", "runs", "nt-r10scr-s0", "ckpt_ema_21837.pt").as_posix()
    return run(fake, "scrrw/roll_scr.sh", "tagx", ck, "R8_LEGAL", dump, *a, env_extra=env or {})


def roll_xt(fake, tag="tagx", env=None):
    wr(str(fake / TOKF), '{"tokens": []}')
    return run(fake, XT, "--roll", "OWN", tag, (fake / TOKF).as_posix(), env_extra=env or {})


def test_roll_scr_happy_path_with_stubs(fake):
    r = roll_scr(fake)
    assert "ZZSROLLED_tagx_R8_LEGAL" in r.stdout and live_refusals(r.stdout) == [], r.stdout[-300:] + r.stderr[-300:]


@pytest.mark.parametrize("marker,kw,rc", [("ZZREFUSE_dump_flag", {"dump": "maybe"}, 9), ("ZZREFUSE_no_ckpt", {"ckpt": "/nonexistent/ck.pt"}, 13)], ids=["ZZREFUSE_dump_flag", "ZZREFUSE_no_ckpt"])
def test_RED_roll_scr_arguments(fake, marker, kw, rc):
    r = roll_scr(fake, **kw)
    assert live_refusals(r.stdout)[:1] == [marker] and r.returncode == rc, r.stdout[-300:]


def test_ZZREFUSE_eval_rank_not_blended_roll_scr(fake):
    _unblend(fake)
    r = roll_scr(fake)
    assert live_refusals(r.stdout)[:1] == ["ZZREFUSE_eval_rank_not_blended"] and r.returncode == 9, r.stdout[-300:]


def test_ZZREFUSE_no_fan_dump_scr_py_roll_scr(fake):
    (fake / "kit" / "scrrw" / "fan_dump_scr.py").unlink()
    r = roll_scr(fake)
    assert live_refusals(r.stdout)[:1] == ["ZZREFUSE_no_fan_dump_scr_py"] and r.returncode == 13, r.stdout[-300:]


@pytest.mark.parametrize("marker,env,rc", [("ZZREFUSE_K0_tagx", {"STUB_K0": "False"}, 13), ("ZZREFUSE_token_tagx", {"STUB_TOKEN": "NONE"}, 14), ("ZZREFUSE_post_gate_tagx_R8_LEGAL", {"STUB_POST": "1"}, 17)],
                         ids=["ZZREFUSE_K0-scr", "ZZREFUSE_token-scr", "ZZREFUSE_post_gate-scr"])
def test_RED_roll_scr_live_refusals(fake, marker, env, rc):
    r = roll_scr(fake, env=env)
    assert live_refusals(r.stdout)[:1] == [marker] and r.returncode == rc, r.stdout[-300:]


def test_roll_xtac_happy_path_with_stubs(fake):
    r = roll_xt(fake)
    assert "ZZXTROLLED_tagx" in r.stdout and live_refusals(r.stdout) == [], r.stdout[-300:] + r.stderr[-300:]


def test_ZZREFUSE_ckpt_md5_tag_xtac_roll(fake):
    wr(str(P(fake, "nt", "runs", "nt-a1-s0", "ckpt_ema_12478.pt")), "other bytes\n")
    r = roll_xt(fake)
    assert live_refusals(r.stdout)[:1] == ["ZZREFUSE_ckpt_md5_tagx"] and r.returncode == 12, r.stdout[-300:]


@pytest.mark.parametrize("marker,env,rc", [("ZZREFUSE_K0_tagx", {"STUB_K0": "False"}, 13), ("ZZREFUSE_token_tagx", {"STUB_TOKEN": "NONE"}, 14), ("ZZREFUSE_post_gate_tagx_R8_LEGAL", {"STUB_POST": "1"}, 17)],
                         ids=["ZZREFUSE_K0-xtac", "ZZREFUSE_token-xtac", "ZZREFUSE_post_gate-xtac"])
def test_RED_xtac_roll_live_refusals(fake, marker, env, rc):
    r = roll_xt(fake, env=env)
    assert live_refusals(r.stdout)[:1] == [marker] and r.returncode == rc, r.stdout[-300:]


# ---- the second queue --------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_ZZREFUSE_queue1_running(fake):
    proc(fake, 5001, "bash", "/home/nvidia/r8ns/nt/r10read_kit/thor_run_queue.sh")
    r = run(fake, Q2, "--dry")
    assert "ZZREFUSE_queue1_running" in C.refusals(r.stdout)
    r = run(fake, Q2)
    assert live_refusals(r.stdout) == ["ZZREFUSE_queue1_running"] and r.returncode == 14 and "ZZTHORQ2_STEP_START" not in r.stdout


@pytest.mark.parametrize("tok", ["thor_start_reads.sh", "thor_a1xc_nt.sh", "thor_r10_nt.sh", "thor_r10_eq.sh", "thor_navtest_read.sh"])
def test_the_first_queues_steps_run_alone_are_also_queue1(fake, tok):
    proc(fake, 5002, "bash", "/x/" + tok, "r10bev")
    assert "ZZREFUSE_queue1_running" in C.refusals(run(fake, Q2, "--dry").stdout)


def test_ZZREFUSE_chain_running(fake):
    proc(fake, 5003, "bash", "./r10s3_e5_chain.sh", "RUN")
    assert "ZZREFUSE_chain_running" in C.refusals(run(fake, Q2, "--dry").stdout)
    r = run(fake, Q2)
    assert live_refusals(r.stdout) == ["ZZREFUSE_chain_running"] and r.returncode == 14 and "ZZTHORQ2_STEP_START" not in r.stdout


def test_ZZREFUSE_trainer_running_queue2(fake):
    proc(fake, 5004, "bash", "/x/launch_tree/stack/ops/sup_refcv7.sh", "nt-r10bev-s0")
    assert "ZZREFUSE_trainer_running" in C.refusals(run(fake, Q2, "--dry").stdout)
    r = run(fake, Q2)
    assert live_refusals(r.stdout) == ["ZZREFUSE_trainer_running"] and r.returncode == 14 and "ZZTHORQ2_STEP_START" not in r.stdout


def test_ZZREFUSE_queue2_running(fake):
    proc(fake, 5005, "bash", "/home/nvidia/r8ns/nt/thor_kit2/thor_run_queue2.sh")
    assert "ZZREFUSE_queue2_running" in C.refusals(run(fake, Q2, "--dry").stdout)
    r = run(fake, Q2)
    assert live_refusals(r.stdout) == ["ZZREFUSE_queue2_running"] and r.returncode == 14


def test_ZZREFUSE_queue_timeout_and_a_wait_is_not_a_refusal_in_dry(fake):
    proc(fake, 5006, "bash", "/x/thor_run_queue.sh")
    r = run(fake, Q2, "--dry", env_extra={"THOR_Q2_WAIT_Q1": "1"})
    assert "DRY_QUEUE the first queue is alive" in r.stdout and "ZZREFUSE_queue1_running" not in C.refusals(r.stdout)
    r = run(fake, Q2, env_extra={"THOR_Q2_WAIT_Q1": "1", "THOR_QUEUE_MAX_S": "0", "THOR_QUEUE_POLL_S": "0"}, bounded=20)
    assert "ZZREFUSE_queue_timeout" in r.stdout and r.returncode == 12 and "ZZTHORQ2_STEP_START" not in r.stdout


@pytest.mark.parametrize("toks", [("bash", "/k/thor_start_reads.sh", "RUN"), ("bash", "./r10s3_wp10_chain.sh", "RUN"), ("/venv/bin/python", "/x/stack/scripts/refc_v3_train.py", "--arm", "hier")])
def test_RED_armed_it_waits_for_the_starter_the_chains_and_the_trainer_then_starts(fake, toks):
    """MM ruling 2026-12-13: armed with THOR_Q2_WAIT_Q1=1 it waits for all three kinds, and starts by itself once they are gone."""
    import threading
    import time
    proc(fake, 5010, *toks)
    P(fake, "nt", "AMENDMENT_ACK_THOR_XTAC.txt").unlink()
    P(fake, "nt", "GO_SCRRW.txt").unlink()
    env = {"THOR_Q2_WAIT_Q1": "1", "THOR_QUEUE_POLL_S": "1"}
    r = run(fake, Q2, env_extra={**env, "THOR_QUEUE_MAX_S": "2"}, bounded=60)
    assert "alive=5010:" in r.stdout and "ZZREFUSE_queue_timeout" in r.stdout and "ZZTHORQ2_STEP_START" not in r.stdout, r.stdout
    t = threading.Thread(target=lambda: (time.sleep(3), shutil.rmtree(fake / "proc" / "5010")))
    t.start()
    r = run(fake, Q2, env_extra={**env, "THOR_QUEUE_MAX_S": "60"}, bounded=90)
    t.join()
    assert "ZZTHORQ2_queue1_gone" in r.stdout and "ZZTHORQ2_STEP_START xtac" in r.stdout and live_refusals(r.stdout) == ["ZZREFUSE_no_go_ack", "ZZREFUSE_no_go"], r.stdout


def test_the_queue_runs_the_two_jobs_independently(fake):
    P(fake, "nt", "AMENDMENT_ACK_THOR_XTAC.txt").unlink()
    r = run(fake, Q2, "--dry")
    assert "ZZTHORQ2_STEP_START xtac" in r.stdout and "ZZTHORQ2_STEP_START scrrw" in r.stdout and "ZZTHORQ2_DRY_END would_refuse_total=1" in r.stdout, r.stdout[-300:]


def test_ZZREFUSE_no_tree_tar_when_the_tree_is_absent_and_the_kit_has_no_tarball(fake):
    shutil.rmtree(fake / "r8ns" / "code" / f"tree_r10_r10scr_{C.C12}_attr")
    r = run(fake, SR, "--dry")
    assert "ZZREFUSE_no_tree_tar" in C.refusals(r.stdout)


def test_ZZREFUSE_missing_input_when_the_installed_tree_has_no_TREE_COMMIT_stamp(fake):
    (fake / "r8ns" / "code" / f"tree_r10_r10scr_{C.C12}_attr" / "TREE_COMMIT.txt").unlink()
    assert "ZZREFUSE_missing_input" in C.refusals(run(fake, SR, "--dry").stdout)


def test_ZZREFUSE_refe_link_broken_text_pin(fake):
    """Live-only (a broken `ln -s` cannot be built on the Windows dev box): pinned as text, with its exit code."""
    s = open(fake / "kit" / "thor_scrrw_dump.sh", encoding="utf-8").read()
    assert "{ echo ZZREFUSE_refe_link_broken; exit 11; }" in s
