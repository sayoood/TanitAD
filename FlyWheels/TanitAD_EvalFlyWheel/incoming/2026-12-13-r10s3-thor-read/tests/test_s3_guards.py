"""The S3 runners' own guards, exercised on a FAKE THOR ROOT (conftest.fake). Every refusal of the runners (thor_s3_nt / _eq / _eqhf / _sample / _d1 / _mech, thor_run_queue3, thor_s3_lib, thor_prep3,
the S3 launcher and the sample roll) has a test whose id carries the refusal's name; code/mutate_refusals.py deletes each refusal once and requires that test to go RED.
DRY tests: full state -> NO refusal at all (the apt-python check is switched off in the fake copy); one broken input -> its refusal by name. LIVE tests: the go stops the run first; the live-only refusals."""
import hashlib
import re
import json
import os
import shutil
import tarfile

import pytest

import conftest as C
from conftest import P, live_refusals, refusals, run, wr

NT_H, NT_F = ("thor_s3_nt.sh", "h", "0"), ("thor_s3_nt.sh", "f", "0")
SA_H, SA_F18 = ("thor_s3_sample.sh", "h", "0", "21837"), ("thor_s3_sample.sh", "f", "0", "18717")
D1_F, D1_H = ("thor_s3_d1.sh", "f", "0"), ("thor_s3_d1.sh", "h", "0")
MECH = ("thor_s3_mech.sh",)
EQ_H = ("thor_s3_eq.sh", "h", "0")
ARMBOUND = [NT_H, NT_F, SA_H, SA_F18, D1_F, D1_H, MECH]
ALL_RUNNERS = ARMBOUND + [EQ_H]


def letter(spec):
    return {"h": "h", "f": "f"}[spec[1]] if len(spec) > 1 else "h"


def ack_of(spec):
    s = spec[0]
    if s == "thor_s3_mech.sh":
        return "AMENDMENT_ACK_THOR_R10S3MECH.txt"
    if s in ("thor_s3_sample.sh", "thor_s3_d1.sh"):
        return "AMENDMENT_ACK_THOR_R10S3SAMPLE.txt"
    return f"AMENDMENT_ACK_THOR_R10S3{letter(spec).upper()}_S0.txt"


def rid(spec):
    return "-".join(spec).replace(".sh", "")


def dry(fake, spec, **kw):
    return run(fake, spec[0], *spec[1:], "--dry", **kw)


def snap(fake):
    """every path under the fake root with its size: a refusal that stops before creating anything leaves this unchanged"""
    return {str(q.relative_to(fake)): (q.stat().st_size if q.is_file() else -1) for q in fake.rglob("*")}


def runp(fake, spec):
    return P(fake, "nt", "runs", f"nt-r10s3{letter(spec)}-s0")


# ---- 1. the full state trips no refusal at all -----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("spec", ALL_RUNNERS, ids=rid)
def test_the_full_state_trips_no_refusal_at_all(fake, spec):
    r = dry(fake, spec)
    assert "ZZDRY_END would_refuse=0" in r.stdout and refusals(r.stdout) == [], (spec, refusals(r.stdout), r.stdout[-400:])


def test_the_full_state_of_the_queue_and_of_eqhf_trips_no_refusal(fake):
    r = run(fake, "thor_run_queue3.sh", "--dry", "mech", "arm:h0", "arm:f0")
    assert "ZZTHORQ3_DRY_END would_refuse_total=0" in r.stdout, r.stdout[-400:]
    for it in ("mech", "d1:h0", "eq:f0", "nt:h0", "sample:f0:18717", "sample:f0:21837"):
        assert f"ZZTHORQ3_STEP_START {it}" in r.stdout, it
    r = run(fake, "thor_s3_eqhf.sh", "0", "--dry")
    assert "ZZR10EQHF_SAME_TREE" in r.stdout and "ZZDRY_END would_refuse=0" in r.stdout


# ---- 2. the run-finished check (card sec. 6.3 C-RUN) ---------------------------------------------------------------------------------------------------------------------------
def _summary(spec, **over):
    return lambda f: wr(str(runp(f, spec) / "summary.json"), C.summary_text(letter(spec), 0, **over))


def _cfg(spec, text):
    return lambda f: wr(str(runp(f, spec) / "config.json"), text)


def _rm_in_summary(spec, key):
    def go(f):
        d = json.loads(runp(f, spec).joinpath("summary.json").read_text())
        d.pop(key)
        wr(str(runp(f, spec) / "summary.json"), json.dumps(d, indent=2))
    return go


def _set_in_summary(spec, key, val):
    def go(f):
        d = json.loads(runp(f, spec).joinpath("summary.json").read_text())
        d[key] = val
        wr(str(runp(f, spec) / "summary.json"), json.dumps(d, indent=2))
    return go


RUN_BREAKS = [   # (marker, breaker(spec) -> f(fake))
    ("ZZREFUSE_run_not_done", lambda s: (lambda f: runp(f, s).joinpath("summary.json").unlink())),
    ("ZZREFUSE_run_not_done", lambda s: _summary(s, done=False)),
    ("ZZREFUSE_run_not_final", lambda s: _summary(s, final_step=24956)),                                  # a trainer-written / full-run summary: not the stop run's record
    ("ZZREFUSE_run_not_final", lambda s: _rm_in_summary(s, "stop_at_step")),                              # a done-marker not written by the stop-aware supervisor
    ("ZZREFUSE_run_no_stop_step", lambda s: _cfg(s, C.config_text().replace('"--stop-at-step",', '"--x",'))),
    ("ZZREFUSE_run_no_stop_step", lambda s: _cfg(s, C.config_text(argv_extra=["--stop-at-step", "21837"]))),    # named twice
    ("ZZREFUSE_run_no_steps", lambda s: _cfg(s, C.config_text().replace('"--steps",', '"--y",'))),
    ("ZZREFUSE_stop_not_the_read_step", lambda s: (lambda f: (wr(str(runp(f, s) / "config.json"), C.config_text(stop=18717)), wr(str(runp(f, s) / "summary.json"), C.summary_text(letter(s), 0, stop=18717))))),
    ("ZZREFUSE_r10_stop_missing", lambda s: _rm_in_summary(s, "r10_stop")),
    ("ZZREFUSE_r10_stop_missing", lambda s: _set_in_summary(s, "r10_stop", {"stopped_at_step": 5, "steps": 24956})),
    ("ZZREFUSE_r10_stop_steps", lambda s: _set_in_summary(s, "r10_stop", {"stopped_at_step": 21837, "steps": 100})),
    ("ZZREFUSE_zerograd_not_pass", lambda s: _set_in_summary(s, "zerograd_gate", {"status": "FAIL"})),
    ("ZZREFUSE_zerograd_not_pass", lambda s: _rm_in_summary(s, "zerograd_gate")),                          # the trainer's own done-marker, before the supervisor's gate looked
    ("ZZREFUSE_zerograd_fail", lambda s: (lambda f: wr(str(runp(f, s) / "ZEROGRAD_FAIL.json"), "{}"))),
    ("ZZREFUSE_stopped_by_pi", lambda s: (lambda f: wr(str(runp(f, s) / "STOPPED.json"), "{}"))),
    ("ZZREFUSE_missing_zerograd", lambda s: (lambda f: runp(f, s).joinpath("zerograd_gate.json").unlink())),
    ("ZZREFUSE_missing_metrics", lambda s: (lambda f: runp(f, s).joinpath("metrics.jsonl").unlink())),
]


@pytest.mark.parametrize("spec", ARMBOUND, ids=rid)
@pytest.mark.parametrize("marker,mk", RUN_BREAKS, ids=[f"{m}-{i}" for i, (m, _) in enumerate(RUN_BREAKS)])
def test_RED_each_unfinished_run_is_refused_by_its_own_name(fake, spec, marker, mk):
    mk(spec)(fake)
    assert marker in refusals(dry(fake, spec).stdout), (marker, refusals(dry(fake, spec).stdout))


@pytest.mark.parametrize("spec", ARMBOUND, ids=rid)
def test_the_stop_at_step_run_as_the_supervisor_records_it_is_accepted(fake, spec):
    out = refusals(dry(fake, spec).stdout)
    assert not [m for m, _ in RUN_BREAKS if m in out], out
    # also the `--stop-at-step=N` argv form and a one-line summary are the same run
    wr(str(runp(fake, spec) / "config.json"), json.dumps({"argv": ["--steps=24956", "--stop-at-step=21837"]}))
    wr(str(runp(fake, spec) / "summary.json"), json.dumps(json.loads(C.summary_text(letter(spec), 0))))
    assert not [m for m, _ in RUN_BREAKS if m in refusals(dry(fake, spec).stdout)]


@pytest.mark.parametrize("spec", ARMBOUND, ids=rid)
def test_the_trainers_config_with_argv_effective_reads_each_flag_once(fake, spec):
    # MM 4a3d05 2026-12-19 (D-S3-ARGVFIX-1): the REAL trainer's config.json (nt-r10s3h-s0, MEASURED) carries `argv` AND `argv_effective`
    # (241 tokens each) and a nested EMPTY anchors.artifact_provenance.argv. Counted over the whole file, every flag read twice and the
    # finished run was refused as ZZREFUSE_run_no_stop_step / ZZREFUSE_run_no_steps. This kit's fixtures wrote `argv` alone.
    a = ["--arm", "x", "--steps", "24956", "--snapshot-steps", "15598,18717,21837,24956", "--stop-at-step", "21837", "--seed", "0"]
    cfg = {"arm": "x", "seed": 0, "argv": a, "argv_effective": list(a), "anchors": {"artifact_provenance": {"argv": []}}}
    wr(str(runp(fake, spec) / "config.json"), json.dumps(cfg, indent=2))
    out = refusals(dry(fake, spec).stdout)
    assert not [m for m, _ in RUN_BREAKS if m in out], out
    # a flag repeated INSIDE argv is still refused by name (the guard's meaning is unchanged)
    cfg["argv"] = a + ["--stop-at-step", "21837"]
    wr(str(runp(fake, spec) / "config.json"), json.dumps(cfg, indent=2))
    assert "ZZREFUSE_run_no_stop_step" in refusals(dry(fake, spec).stdout)


def test_ZZREFUSE_admit_stopped_is_s2_only(fake):
    r = dry(fake, NT_H, env_extra={"R10_ADMIT_STOPPED": "1"})
    assert "ZZREFUSE_admit_stopped_is_s2_only" in refusals(r.stdout)


# ---- 3. inputs, pins, trees, batteries -------------------------------------------------------------------------------------------------------------------------------------
def _kill_ack(spec): return lambda f: P(f, "nt", ack_of(spec)).unlink()
def _unseal(f): wr(str(f / "kit" / "s3" / "PREREG_R10S3.sha256.txt"), "0" * 64 + "  PREREG_R10S3.md\n")
def _no_card(f): (f / "kit" / "s3" / "PREREG_R10S3.md").unlink()
def _unseal_a4(f): wr(str(f / "kit" / "xtac" / "PREREG_XTAC_AMENDMENT4.sha256.txt"), "0" * 64 + "  x\n")
def _unseal_xt(f): wr(str(f / "kit" / "xtac" / "PREREG_XTAC.sha256.txt"), "0" * 64 + "  x\n")
def _empty_pin(spec):
    def go(f):
        t = (f / "kit" / "s3_pins.env").read_text()
        wr(str(f / "kit" / "s3_pins.env"), t.replace(f"S3_COMMIT_{letter(spec).upper()}0={C.COMMIT}", f"S3_COMMIT_{letter(spec).upper()}0="))
    return go
def _moved_pin(spec): return lambda f: wr(str(P(f, "nt", "runs.d", f"nt-r10s3{letter(spec)}-s0.env")), "export COMMIT=" + "9" * 40 + "\n")
def _tree_wrong(spec): return lambda f: wr(str(P(f, "code", f"tree_r10_r10s3{letter(spec)}_{C.C12}", "TREE_COMMIT.txt")), "9" * 40 + " other\n")
def _tree_gone(spec): return lambda f: shutil.rmtree(P(f, "code", f"tree_r10_r10s3{letter(spec)}_{C.C12}"))
def _batt_differs(spec): return lambda f: wr(str(P(f, "code", f"batt_r10_r10s3{letter(spec)}_{C.C12}", "refcv8_eval_remap_devbox.json")), "different\n")
def _batt_repoint(spec): return lambda f: wr(str(P(f, "code", f"batt_r10_r10s3{letter(spec)}_{C.C12}", "r8_repoint.py")), "different\n")
def _ovr_missing_path(spec):
    def go(f):
        t = P(f, "code", f"tree_r10_r10s3{letter(spec)}_{C.C12}", "stack", "ops", "refcv8nt_eval_remap_thor.json")
        ov = json.dumps({"--agent-join": "/c/definitely/not/here.json"}, indent=1) + "\n"
        wr(str(t), ov)
        wr(str(P(f, "code", f"batt_r10_r10s3{letter(spec)}_{C.C12}", "refcv8_eval_remap_devbox.json")), ov)
    return go
def _ovr_not_abs(spec):
    def go(f):
        ov = json.dumps({"--agent-join": "relative/path.json"}, indent=1) + "\n"
        wr(str(P(f, "code", f"tree_r10_r10s3{letter(spec)}_{C.C12}", "stack", "ops", "refcv8nt_eval_remap_thor.json")), ov)
        wr(str(P(f, "code", f"batt_r10_r10s3{letter(spec)}_{C.C12}", "refcv8_eval_remap_devbox.json")), ov)
    return go
def _no_cfg(spec): return lambda f: runp(f, spec).joinpath("config.json").unlink()
def _no_ckpt(spec): return lambda f: runp(f, spec).joinpath(f"ckpt_ema_{spec[3] if len(spec) > 3 else '21837'}.pt").unlink()


ARM_BREAKS = [
    ("ZZREFUSE_no_go_ack", _kill_ack), ("ZZREFUSE_card_not_sealed", lambda s: _unseal), ("ZZREFUSE_card_not_sealed", lambda s: _no_card),
    ("ZZREFUSE_no_arm_tree_commit", _empty_pin), ("ZZREFUSE_arm_tree_pin", _moved_pin), ("ZZREFUSE_arm_tree", _tree_wrong), ("ZZREFUSE_no_tree_tar", _tree_gone),
    ("ZZREFUSE_arm_batt", _batt_differs), ("ZZREFUSE_arm_batt", _batt_repoint), ("ZZREFUSE_arm_eval_override_file", _ovr_missing_path), ("ZZREFUSE_arm_eval_override_file", _ovr_not_abs),
    ("ZZREFUSE_arm_config", _no_cfg), ("ZZREFUSE_missing", _no_ckpt),
]


@pytest.mark.parametrize("spec", ARMBOUND, ids=rid)
@pytest.mark.parametrize("marker,mk", ARM_BREAKS, ids=[f"{m}-{i}" for i, (m, _) in enumerate(ARM_BREAKS)])
def test_RED_each_broken_arm_input_is_refused_by_its_own_name(fake, spec, marker, mk):
    mk(spec)(fake)
    out = refusals(dry(fake, spec).stdout)
    assert any(m == marker or (marker == "ZZREFUSE_missing" and m.startswith("ZZREFUSE_missing")) for m in out), (marker, out)


@pytest.mark.parametrize("marker,breaker", [("ZZREFUSE_prereg_not_sealed", _unseal_xt), ("ZZREFUSE_amendment4_not_sealed", _unseal_a4)], ids=["prereg_not_sealed", "amendment4_not_sealed"])
def test_RED_the_mechanism_check_needs_both_sealed_x_tac_texts(fake, marker, breaker):
    breaker(fake)
    assert marker in refusals(dry(fake, MECH).stdout)


def test_RED_amendment4_text_missing_is_also_not_sealed(fake):
    (fake / "kit" / "xtac" / "PREREG_XTAC_AMENDMENT4.md").unlink()
    assert "ZZREFUSE_amendment4_not_sealed" in refusals(dry(fake, MECH).stdout)


def test_RED_a_real_kit_has_no_sealed_text_and_no_pin_so_it_refuses(tmp_path):
    """The kit as the layout script ships it (no s3/ text, empty pins): the dry run lists the three named refusals."""
    kit = tmp_path / "kit"
    C.L.assemble(C.INC, str(kit))
    r = C.subprocess.run([C.BASH, (kit / "thor_s3_nt.sh").as_posix(), "h", "0", "--dry"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "THOR_KIT": kit.as_posix(), "PROC_ROOT": (tmp_path / "p").as_posix()})
    out = refusals(r.stdout)
    assert "ZZREFUSE_card_not_sealed" in out and "ZZREFUSE_no_arm_tree_commit" in out, out


MISSING_INPUTS = {
    "nt": [("navtest", "inputs", "navtest_inputs.json.gz"), ("navtest_read", "prep", "shard_k0of4.json"), ("navtest_read", "controls", "STOP_navtest.csv"), ("code", "navtest_read", "r8nt_score.py"),
           ("code", "thor", "r8ns_bridge_wrap.py"), ("navtest", "nsexp", "w3_navtest_v1"), ("navtest_read", "prep", "G1_CHECK.json")],
    "sample": [("navtrain", "NAVTRAIN_SAMPLE_TOKENS.json"), ("navtrain", "inputs", "navtrain_sample_inputs.json.gz"), ("code", "navtrain", "navtrain_cache_score.py"),
               ("navtrain", "nsexp", "r8sel_navtrain", "metric_cache_navtrain_sample")],
}


def _rmp(*rel):
    def go(f):
        p = P(f, *rel)
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    return go


@pytest.mark.parametrize("rel", MISSING_INPUTS["nt"], ids=lambda r: "nt-" + r[-1])
def test_ZZREFUSE_missing_input_nt(fake, rel):
    _rmp(*rel)(fake)
    out = refusals(dry(fake, NT_H).stdout)
    assert any(m.startswith("ZZREFUSE_missing") or m == "ZZREFUSE_G1" for m in out), out


SAMPLE_INPUT_CASES = [(rel, SA_H) for rel in MISSING_INPUTS["sample"]] + [(rel, s) for rel in MISSING_INPUTS["sample"][:2] for s in (D1_F, MECH)]   # the roll+score inputs belong to the sample runner only


@pytest.mark.parametrize("rel,spec", SAMPLE_INPUT_CASES, ids=[f"{rid(s)}-{r[-1]}" for r, s in SAMPLE_INPUT_CASES])
def test_ZZREFUSE_missing_input_sample(fake, rel, spec):
    _rmp(*rel)(fake)
    out = refusals(dry(fake, spec).stdout)
    assert any(m.startswith("ZZREFUSE_missing") for m in out), out


@pytest.mark.parametrize("spec", [NT_H, SA_H, D1_F, MECH], ids=rid)
def test_ZZREFUSE_missing_input_the_kit_files(fake, spec):
    for kf in ("thor_s3_roll_sample.sh", "thor_s3_score_sample.sh", "xtac/code/tac_probe.py", "x2x3/x3_identity_check.py", "thor_s3_mech.sh"):
        if (fake / "kit" / kf).exists():
            os.rename(fake / "kit" / kf, fake / "kit" / (kf + ".away"))
            out = refusals(dry(fake, spec).stdout)
            os.rename(fake / "kit" / (kf + ".away"), fake / "kit" / kf)
            used = {"thor_s3_roll_sample.sh": SA_H, "thor_s3_score_sample.sh": SA_H, "xtac/code/tac_probe.py": MECH, "x2x3/x3_identity_check.py": MECH, "thor_s3_mech.sh": D1_F}
            if used[kf] == spec:
                assert "ZZREFUSE_missing_input" in out, (kf, out)


@pytest.mark.parametrize("spec", [NT_H, SA_H, D1_F, MECH], ids=rid)
def test_ZZREFUSE_disk_lt15G(fake, spec):
    assert "ZZREFUSE_disk_lt15G" in refusals(dry(fake, spec, env_extra={"STUB_DF": "14"}).stdout) or spec == NT_H


def test_ZZREFUSE_disk_lt15G_nt_preflight(fake):
    assert "ZZREFUSE_disk_lt15G" in refusals(dry(fake, NT_H, env_extra={"STUB_DF": "14"}).stdout)


# ---- 4. the comparator (the first kit's Thor A1X-C read) and the EQ-A1XC control ------------------------------------------------------------------------------------------------
def test_ZZREFUSE_a1xc_read_not_done(fake):
    P(fake, "nt", "thor_read", "a1xc", "THOR_MARKERS.txt").unlink()
    assert "ZZREFUSE_a1xc_read_not_done" in refusals(dry(fake, NT_H).stdout)
    assert "ZZREFUSE_a1xc_read_not_done" in refusals(dry(fake, EQ_H).stdout)


def test_ZZREFUSE_step_not_the_control_step(fake):
    wr(str(P(fake, "nt", "thor_read", "a1xc", "THOR_MARKERS.txt")), "ZZNT_ALL_DONE chosen=18717 backend=thor\n")
    assert "ZZREFUSE_step_not_the_control_step" in refusals(dry(fake, NT_H).stdout)


@pytest.mark.parametrize("how", ["missing", "fail", "other_tree"])
def test_ZZREFUSE_eq_a1xc_not_pass(fake, how):
    p = P(fake, "nt", "thor_read", "r10s3h_s0", "eq_a1xc", "EQ_A1XC.json")
    if how == "missing":
        p.unlink()
    elif how == "fail":
        wr(str(p), json.dumps({"verdict": "FAIL", "tree_commit": C.COMMIT}))
    else:
        wr(str(p), json.dumps({"verdict": "PASS", "tree_commit": "9" * 40}))
    assert "ZZREFUSE_eq_a1xc_not_pass" in refusals(dry(fake, NT_H).stdout)


def test_ZZREFUSE_missing_banked_rows_eq(fake):
    P(fake, "nt", "thor_read", "a1xc", "navtest", "xc_SMOKE20", "bridge_navtest", "rows_R8_LEGAL_s1.jsonl").unlink()
    assert "ZZREFUSE_missing_banked_rows" in refusals(dry(fake, EQ_H).stdout)


def test_ZZREFUSE_eq_config(fake):
    C.sub(fake / "kit" / "thor_env.sh", "CFG=$THOR_A1_BRIDGE_CFG; X23=$THOR_X/eq_a1xc", "CFG=$THOR_RUN/config.json; X23=$THOR_X/eq_a1xc")
    assert "ZZREFUSE_eq_config" in refusals(dry(fake, EQ_H).stdout)


def test_ZZREFUSE_md5_pair_eq_live(fake):
    r = run(fake, *EQ_H)         # LIVE: the fake A1X-C checkpoint is not the pinned bytes
    assert live_refusals(r.stdout) == ["ZZREFUSE_md5_pair"] and r.returncode == 10, r.stdout[-300:]


# ---- 5. the trainer / chain rules (thor_queue.sh, UNCHANGED) ------------------------------------------------------------------------------------------------------------------
def proc(fake, pid, *toks):
    wr(str(fake / "proc" / str(pid) / "cmdline"), b"\0".join(t.encode() for t in toks) + b"\0")


TRAIN = ("/home/nvidia/venvs/tanitad-train/bin/python", "/x/launch_tree/stack/scripts/refc_v3_train.py", "--arm", "hier")


@pytest.mark.parametrize("spec", ALL_RUNNERS, ids=rid)
def test_ZZREFUSE_trainer_running_in_each_runner(fake, spec):
    proc(fake, 4242, *TRAIN)
    assert "ZZREFUSE_trainer_running" in refusals(dry(fake, spec).stdout)
    r = run(fake, spec[0], *spec[1:])       # LIVE: refused with the named marker, exit 14, nothing created
    assert live_refusals(r.stdout) == ["ZZREFUSE_trainer_running"] and r.returncode == 14 and not P(fake, "nt", "thor_read", "r10s3h_s0", "navtest").exists(), r.stdout[-300:]


def test_ZZREFUSE_trainer_running_eqhf_and_queue(fake_eqhf):
    proc(fake_eqhf, 4242, *TRAIN)
    assert "ZZREFUSE_trainer_running" in refusals(run(fake_eqhf, "thor_s3_eqhf.sh", "0", "--dry").stdout)
    r = run(fake_eqhf, "thor_run_queue3.sh", "--dry", "mech")
    assert "ZZREFUSE_trainer_running" in refusals(r.stdout)


@pytest.mark.parametrize("spec", ARMBOUND, ids=rid)
def test_ZZREFUSE_no_go_ack_live_stops_at_the_go_before_anything_else(fake, spec):
    P(fake, "nt", ack_of(spec)).unlink()
    before = snap(fake)
    r = run(fake, spec[0], *spec[1:])
    refs = live_refusals(r.stdout)
    assert refs == ["ZZREFUSE_no_go_ack"] and r.returncode == 10, (refs, r.returncode, r.stdout[-300:])
    assert snap(fake) == before, "a LIVE run without its go created or changed something before stopping at the go"


@pytest.mark.parametrize("spec", ARMBOUND, ids=rid)
def test_ZZREFUSE_no_go_ack_empty_file_is_not_a_go(fake, spec):
    wr(str(P(fake, "nt", ack_of(spec))), "")
    r = run(fake, spec[0], *spec[1:])
    assert live_refusals(r.stdout) == ["ZZREFUSE_no_go_ack"] and r.returncode == 10


@pytest.mark.parametrize("spec", ARMBOUND, ids=rid)
def test_ZZREFUSE_no_go_ack_another_reads_go_is_not_this_reads_go(fake, spec):
    """Each navtest read needs its OWN go: the H s0 file does not open F s0 (and the sample / mech go files open nothing else)."""
    for f in (P(fake, "nt").glob("AMENDMENT_ACK_THOR_R10S3*.txt")):
        if f.name != ack_of(spec):
            continue
    P(fake, "nt", ack_of(spec)).unlink()
    for other in ("AMENDMENT_ACK_THOR_R10S3H_S0.txt", "AMENDMENT_ACK_THOR_R10S3F_S0.txt", "AMENDMENT_ACK_THOR_R10S3MECH.txt", "AMENDMENT_ACK_THOR_R10S3SAMPLE.txt"):
        if other != ack_of(spec):
            wr(str(P(fake, "nt", other)), "go (test)\n")
    r = run(fake, spec[0], *spec[1:])
    assert live_refusals(r.stdout) == ["ZZREFUSE_no_go_ack"] and r.returncode == 10


def test_ZZREFUSE_lever_unreachable_live_nt(fake):
    r = run(fake, *NT_H, env_extra={"STUB_REACH": "FAIL"})
    assert "ZZREFUSE_lever_unreachable" in live_refusals(r.stdout) and r.returncode == 10, r.stdout[-400:]


@pytest.mark.parametrize("spec", [SA_H, D1_F, MECH], ids=rid)
def test_ZZREFUSE_lever_unreachable_live_lib(fake, spec):
    r = run(fake, spec[0], *spec[1:], env_extra={"STUB_REACH": "FAIL"})
    assert live_refusals(r.stdout)[-1:] == ["ZZREFUSE_lever_unreachable"] and r.returncode == 10, r.stdout[-400:]


# ---- 6. the tree installer, live (a real tiny tarball) ------------------------------------------------------------------------------------------------------------------------
def tiny_tree(fake, letter_="h", corrupt=None):
    src = fake / "treesrc"
    files = {"stack/a.py": b"a\n", "stack/ops/refcv8nt_eval_remap_thor.json": tiny_tree.ovr}
    tar = fake / "kit" / "trees" / f"r10s3{letter_}_{C.C12}.tar.gz"
    os.makedirs(tar.parent, exist_ok=True)
    os.makedirs(fake / "kit" / "blobs", exist_ok=True)
    with tarfile.open(tar, "w:gz") as t:
        for rel, d in files.items():
            wr(str(src / rel), d if corrupt != rel else b"corrupt\n")
            t.add(str(src / rel), arcname=rel)
        if corrupt == "extra":
            wr(str(src / "extra.py"), b"x\n")
            t.add(str(src / "extra.py"), arcname="extra.py")
    wr(str(tar) + ".sha256", hashlib.sha256(tar.read_bytes()).hexdigest() + "  " + tar.name + "\n")
    wr(str(fake / "kit" / "blobs" / f"r10s3{letter_}_{C.C12}_tree_blobs.tsv"), "".join(f"{C.blob1(d)} {rel}\n" for rel, d in files.items()))
    return tar


@pytest.mark.parametrize("how,marker", [("ok", None), ("corrupt", "ZZREFUSE_tree_blob"), ("extra", "ZZREFUSE_tree_extra_files"), ("tarsha", "ZZREFUSE_tree_tar_sha")], ids=["installs", "tree_blob", "tree_extra_files", "tree_tar_sha"])
def test_the_tree_installer_verifies_every_file_by_git_blob(fake, how, marker):
    tiny_tree.ovr = P(fake, "code", f"tree_r10_r10s3h_{C.C12}", "stack", "ops", "refcv8nt_eval_remap_thor.json").read_bytes()
    shutil.rmtree(P(fake, "code", f"tree_r10_r10s3h_{C.C12}"))
    tar = tiny_tree(fake, "h", corrupt={"ok": None, "corrupt": "stack/a.py", "extra": "extra", "tarsha": None}[how])
    if how == "tarsha":
        wr(str(tar) + ".sha256", "0" * 64 + "  x\n")
    r = run(fake, "thor_s3_sample.sh", "h", "0", "21837")
    if marker is None:      # installed; the run then goes on and stops later (the fake has no real roll): the tree marker is what matters
        assert "ZZTHORTREE_OK r10s3h" in r.stdout, r.stdout[-500:]
    else:
        assert marker in r.stdout and r.returncode == 11, r.stdout[-500:]
        assert not P(fake, "code", f"tree_r10_r10s3h_{C.C12}").exists()


# ---- 7. the sample read, the S3 launcher, the sample roll, the mechanism check's roll (live, stubbed) ----------------------------------------------------------------------------
def env_job(letter_="h", sub="sample", extra=None):
    e = {"THOR_JOB": f"r10s3{letter_}", "THOR_TSEED": "0", "THOR_SUB": sub}
    e.update(extra or {})
    return e


def md5x():
    return hashlib.md5(b"x\n").hexdigest()


@pytest.mark.parametrize("env,marker,rc", [({"STUB_K0": "False"}, "ZZREFUSE_K0_t1", 13), ({"STUB_TOKEN": "NONE"}, "ZZREFUSE_token_t1", 14), ({"STUB_POST": "1"}, "ZZREFUSE_post_gate_t1_R8_LEGAL", 17)],
                         ids=["K0", "token", "post_gate"])
def test_the_sample_roll_refuses_by_name_live(fake, env, marker, rc):
    ck = runp(fake, SA_H) / "ckpt_ema_21837.pt"
    r = run(fake, "thor_s3_roll_sample.sh", "t1", ck.as_posix(), "R8_LEGAL,R8_LEGAL_s1", env_extra={**env_job(), **env})
    assert marker in live_refusals(r.stdout) and r.returncode == rc, (r.returncode, r.stdout[-400:], r.stderr[-300:])


def test_ZZREFUSE_no_ckpt_and_no_thor_job_sample_roll(fake):
    r = run(fake, "thor_s3_roll_sample.sh", "t1", (fake / "none.pt").as_posix(), "R8_LEGAL", env_extra=env_job())
    assert live_refusals(r.stdout) == ["ZZREFUSE_no_ckpt"] and r.returncode == 13, (r.stdout, r.stderr)
    r = run(fake, "thor_s3_roll_sample.sh", "t1", (runp(fake, SA_H) / "ckpt_ema_21837.pt").as_posix(), "R8_LEGAL", env_extra={"THOR_JOB": "r10s3h", "THOR_SUB": "sample"}, drop=("THOR_TSEED",))
    assert "ZZREFUSE_bad_train_seed" in r.stdout or "ZZREFUSE_no_thor_job" in r.stdout


def test_the_sample_roll_passes_every_stubbed_check_and_marks_each_arm(fake):
    ck = runp(fake, SA_H) / "ckpt_ema_21837.pt"
    r = run(fake, "thor_s3_roll_sample.sh", "t1", ck.as_posix(), "R8_LEGAL,R8_LEGAL_s1", env_extra=env_job())
    assert "ZZWROLLED_t1_R8_LEGAL" in r.stdout and "ZZWROLLED_t1_R8_LEGAL_s1" in r.stdout and live_refusals(r.stdout) == [], r.stdout[-400:]


S3L = ("thor_s3_navtest_read.sh",)


def launcher(fake, *args, env=None):
    ck = runp(fake, NT_H) / "ckpt_ema_21837.pt"
    a = list(args) or ["r3h", ck.as_posix(), md5x(), "none", "SMOKE20"]
    return run(fake, "thor_s3_navtest_read.sh", *a, env_extra={**env_job("h", "nt"), **(env or {})})


def test_the_s3_launcher_passes_every_stubbed_check_on_smoke20(fake):
    r = launcher(fake)
    assert "ZZNAVTESTDONE_r3h" in r.stdout and live_refusals(r.stdout) == [], r.stdout[-500:]


@pytest.mark.parametrize("args,env,marker,rc", [
    ((["r3h", "x", md5x(), "on", "SMOKE20"]), {}, "ZZREFUSE_knock_arg", 9),
    ((["r3h", "x", md5x(), "none", "WEIRD"]), {}, "ZZREFUSE_mode", 9),
    ((["r3h", "CK", "0" * 32, "none", "SMOKE20"]), {}, "ZZREFUSE_md5", 10),
    ((["r3h", "CK", md5x(), "none", "FULL"]), {"NOGO": "1"}, "ZZREFUSE_no_go_ack", 10),
    ((["r3h", "CK", md5x(), "none", "SMOKE20"]), {"STUB_K0": "False"}, "ZZREFUSE_K0", 13),
    ((["r3h", "CK", md5x(), "none", "SMOKE20"]), {"STUB_TOKEN": "NONE"}, "ZZREFUSE_token", 14),
    ((["r3h", "CK", md5x(), "none", "SMOKE20"]), {"STUB_POST": "1"}, "ZZREFUSE_post_gate", 17),
    ((["r3h", "CK", md5x(), "none", "SMOKE20"]), {"STUB_TGPCHK": "1"}, "ZZREFUSE_tgp_export", 18),
    ((["r3h", "CK", md5x(), "none", "SMOKE20"]), {"STUB_DF": "14"}, "ZZREFUSE_disk_lt15G", 12),
    ((["r3h", "CK", md5x(), "none", "SMOKE20"]), {"NOINP": "1"}, "ZZREFUSE_missing_navtest_inputs.json.gz", 11),
], ids=["knock_arg", "mode", "md5", "no_go_ack", "K0", "token", "post_gate", "tgp_export", "disk_lt15G", "missing"])
def test_the_s3_launcher_refuses_by_name_live(fake, args, env, marker, rc):
    ck = (runp(fake, NT_H) / "ckpt_ema_21837.pt").as_posix()
    args = [ck if a == "CK" else a for a in args]
    env = dict(env)
    if env.pop("NOGO", None):
        P(fake, "nt", "AMENDMENT_ACK_THOR_R10S3H_S0.txt").unlink()
    if env.pop("NOINP", None):
        P(fake, "navtest", "inputs", "navtest_inputs.json.gz").unlink()
    r = launcher(fake, *args, env=env)
    assert marker in live_refusals(r.stdout) and r.returncode == rc, (marker, r.returncode, r.stdout[-400:])


def test_the_s3_launcher_runs_the_bridge_through_the_tgp_wrapper_only(fake):
    t = (fake / "kit" / "thor_s3_navtest_read.sh").read_text()
    assert t.count("r10_s3_tgpseam.py") == 2 and "--check $OUT/bridge_navtest $NEXP" in t and "gate_knockout.py" in t   # the knockout branch is dead code: knock_arg refuses anything but none


@pytest.mark.parametrize("env,marker,rc", [({"STUB_K0": "False"}, "ZZREFUSE_K0_t1", 13), ({"STUB_TOKEN": "NONE"}, "ZZREFUSE_token_t1", 14), ({"STUB_POST": "1"}, "ZZREFUSE_post_gate_t1_R8_LEGAL", 17),
                                            ({"MD5LIST": "bad"}, "ZZREFUSE_ckpt_md5_t1", 12)], ids=["K0", "token", "post_gate", "ckpt_md5"])
def test_the_mechanism_roll_refuses_by_name_live(fake, env, marker, rc):
    env = dict(env)
    md5l = P(fake, "nt", "thor_read", "r10s3h_s0", "thor_md5_mech_21837.txt")
    wr(str(md5l), (("0" * 32) if env.pop("MD5LIST", None) else md5x()) + "  /x/ckpt_ema_21837.pt\n")
    tok = fake / "toks.json"
    wr(str(tok), json.dumps({"tokens": ["a", "b"]}))
    r = run(fake, "thor_s3_mech.sh", "--roll", "OWN", "t1", tok.as_posix(), env_extra={**env_job("h", "mech"), **env})
    assert marker in "\n".join(l.split()[0] for l in r.stdout.splitlines() if l.startswith("ZZREFUSE_")) and r.returncode == rc, (r.returncode, r.stdout[-400:], r.stderr[-300:])


def test_the_mechanism_roll_passes_when_the_record_agrees(fake):
    wr(str(P(fake, "nt", "thor_read", "r10s3h_s0", "thor_md5_mech_21837.txt")), md5x() + "  /x/ckpt_ema_21837.pt\n")
    tok = fake / "toks.json"
    wr(str(tok), json.dumps({"tokens": ["a"]}))
    r = run(fake, "thor_s3_mech.sh", "--roll", "OWN", "t1", tok.as_posix(), env_extra=env_job("h", "mech"))
    assert live_refusals(r.stdout) == [], r.stdout[-400:]


# ---- 8. C-EQHF -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def eqhf_state(f):
    hdir = P(f, "nt", "thor_read", "r10s3h_s0")
    for a in ("R8_LEGAL", "R8_LEGAL_s1"):
        wr(str(hdir / "navtest" / "r3h_SMOKE20" / "bridge_navtest" / f"rows_{a}.jsonl"))
    wr(str(hdir / "thor_md5_nt_21837.txt"), md5x() + "  /x/ckpt_ema_21837.pt\n")


EQHF = ("thor_s3_eqhf.sh", "0")


def test_eqhf_full_state_with_different_commits_has_no_refusal_and_plans_the_re_roll(fake_eqhf):
    eqhf_state(fake_eqhf)
    r = run(fake_eqhf, *EQHF, "--dry")
    assert "ZZDRY_END would_refuse=0" in r.stdout and "ZZR10EQHF_SAME_TREE" not in r.stdout and "thor_s3_navtest_read.sh" in r.stdout, r.stdout[-600:]


@pytest.mark.parametrize("how,marker", [("nopin", "ZZREFUSE_no_arm_tree_commit"), ("rows", "ZZREFUSE_missing_banked_rows"), ("mdlist", "ZZREFUSE_md5_not_in_list"), ("pin", "ZZREFUSE_arm_tree_pin"),
                                        ("tree", "ZZREFUSE_no_tree_tar"), ("batt", "ZZREFUSE_arm_batt"), ("input", "ZZREFUSE_missing_input")],
                         ids=["no_arm_tree_commit", "missing_banked_rows", "md5_not_in_list", "arm_tree_pin", "no_tree_tar", "arm_batt", "missing_input"])
def test_ZZREFUSE_eqhf_inputs(fake_eqhf, how, marker):
    f = fake_eqhf
    eqhf_state(f)
    if how == "nopin":
        t = (f / "kit" / "s3_pins.env").read_text()
        wr(str(f / "kit" / "s3_pins.env"), t.replace(f"S3_COMMIT_H0={C.COMMIT}", "S3_COMMIT_H0="))
    elif how == "rows":
        P(f, "nt", "thor_read", "r10s3h_s0", "navtest", "r3h_SMOKE20", "bridge_navtest", "rows_R8_LEGAL.jsonl").unlink()
    elif how == "mdlist":
        P(f, "nt", "thor_read", "r10s3h_s0", "thor_md5_nt_21837.txt").unlink()
    elif how == "pin":
        wr(str(P(f, "nt", "runs.d", "nt-r10s3f-s0.env")), "export COMMIT=" + "9" * 40 + "\n")
    elif how == "tree":
        shutil.rmtree(P(f, "code", f"tree_r10_r10s3f_{C.COMMIT_F[:12]}"))
    elif how == "batt":
        wr(str(P(f, "code", f"batt_r10_r10s3f_{C.COMMIT_F[:12]}", "refcv8_eval_remap_devbox.json")), "different\n")
    elif how == "input":
        P(f, "navtest_read", "prep", "smoke20_tokens.json").unlink()
    assert marker in refusals(run(f, *EQHF, "--dry").stdout)


def test_ZZREFUSE_eqhf_config(fake_eqhf):
    eqhf_state(fake_eqhf)
    C.sub(fake_eqhf / "kit" / "thor_env.sh", "if [ \"$THOR_EQ\" = 2 ]; then CFG=$THOR_HRUN/config.json;", "if [ \"$THOR_EQ\" = 2 ]; then CFG=$THOR_RUN/config.json;")
    assert "ZZREFUSE_eqhf_config" in refusals(run(fake_eqhf, *EQHF, "--dry").stdout)


def test_ZZREFUSE_md5_pair_eqhf_live(fake_eqhf):
    eqhf_state(fake_eqhf)
    wr(str(P(fake_eqhf, "nt", "thor_read", "r10s3h_s0", "thor_md5_nt_21837.txt")), "0" * 32 + "  /x/ckpt_ema_21837.pt\n")
    r = run(fake_eqhf, *EQHF)
    assert "ZZREFUSE_md5_pair" in live_refusals(r.stdout) and r.returncode == 10, r.stdout[-400:]


# ---- 9. the queue driver --------------------------------------------------------------------------------------------------------------------------------------------------------
def test_ZZREFUSE_no_items_and_bad_item(fake):
    before = snap(fake)
    r = run(fake, "thor_run_queue3.sh")
    assert live_refusals(r.stdout) == ["ZZREFUSE_no_items"] and r.returncode == 9 and snap(fake) == before
    for bad in ("h0", "nt:x9", "nt:h2", "arm:", "eqhf:h", "sample:h0:18717", "mech:h0"):
        before = snap(fake)
        r = run(fake, "thor_run_queue3.sh", "mech", bad)          # LIVE: refuses before anything is created (the dry run lists and goes on)
        assert live_refusals(r.stdout) == ["ZZREFUSE_bad_item"] and r.returncode == 9, (bad, r.stdout[-300:])
        assert "ZZTHORQ3_STEP_START" not in r.stdout and snap(fake) == before
        assert "ZZREFUSE_bad_item" in refusals(run(fake, "thor_run_queue3.sh", "--dry", "mech", bad).stdout)


def test_ZZREFUSE_queue3_running(fake):
    proc(fake, 777, "bash", "/x/thor_kit3/thor_run_queue3.sh", "mech")
    assert "ZZREFUSE_queue3_running" in refusals(run(fake, "thor_run_queue3.sh", "--dry", "mech").stdout)


@pytest.mark.parametrize("tok", ["thor_run_queue.sh", "thor_r10_nt.sh", "thor_start_reads.sh", "thor_run_queue2.sh", "thor_xtac.sh", "thor_scrrw_dump.sh"])
def test_ZZREFUSE_queue_ahead_running(fake, tok):
    proc(fake, 778, "bash", "/x/" + tok)
    r = run(fake, "thor_run_queue3.sh", "--dry", "mech")
    assert "ZZREFUSE_queue_ahead_running" in refusals(r.stdout)
    r = run(fake, "thor_run_queue3.sh", "--dry", "mech", env_extra={"THOR_Q3_WAIT": "1"})        # the armed form WAITS: a wait, never a refusal
    assert "ZZREFUSE_queue_ahead_running" not in refusals(r.stdout) and "DRY_QUEUE something ahead is alive" in r.stdout


def test_ZZREFUSE_chain_running_and_queue_timeout(fake):
    proc(fake, 779, "bash", "/x/r10s3_e5_chain.sh")
    assert "ZZREFUSE_chain_running" in refusals(run(fake, "thor_run_queue3.sh", "--dry", "mech").stdout)
    r = run(fake, "thor_run_queue3.sh", "mech", env_extra={"THOR_Q3_WAIT": "1", "THOR_QUEUE_MAX_S": "0", "THOR_QUEUE_POLL_S": "1"})
    assert "ZZREFUSE_queue_timeout" in r.stdout and r.returncode == 12


def test_ZZREFUSE_the_queue_stops_at_the_go_in_each_step_live(fake):
    P(fake, "nt", "AMENDMENT_ACK_THOR_R10S3MECH.txt").unlink()
    r = run(fake, "thor_run_queue3.sh", "mech")
    assert "ZZREFUSE_no_go_ack" in r.stdout and "ZZTHORQ3_STEP_END mech rc=10" in r.stdout


def test_nt_is_skipped_without_a_pass_eq_record_in_a_live_queue(fake):
    P(fake, "nt", "thor_read", "r10s3h_s0", "eq_a1xc", "EQ_A1XC.json").unlink()
    r = run(fake, "thor_run_queue3.sh", "nt:h0")
    assert "ZZTHORQ3_SKIP nt:h0" in r.stdout and "ZZTHORQ3_STEP_START nt:h0" not in r.stdout


def test_the_arm_list_expands_and_runs_in_the_given_order(fake):
    r = run(fake, "thor_run_queue3.sh", "--dry", "arm:f0", "mech")
    order = [l.split()[1] for l in r.stdout.splitlines() if l.startswith("ZZTHORQ3_STEP_START")]
    assert order == ["d1:f0", "eq:f0", "nt:f0", "sample:f0:18717", "sample:f0:21837", "mech"], order


# ---- 10. argument validation: every runner refuses a bad arm / training seed / step by name, exit 9, before anything starts ---------------------------------------------------------
ARG_RUNNERS = ["thor_s3_nt.sh", "thor_s3_eq.sh", "thor_s3_sample.sh", "thor_s3_d1.sh"]


@pytest.mark.parametrize("script", ARG_RUNNERS)
def test_ZZREFUSE_bad_arm(fake, script):
    before = snap(fake)
    r = run(fake, script, "x", "0", "21837")
    assert r.returncode == 9 and r.stdout.startswith(f"{script[:-3]} start") is False and "ZZREFUSE_bad_arm" in r.stdout and "start " not in r.stdout.replace("usage", ""), r.stdout[-200:]
    assert snap(fake) == before


@pytest.mark.parametrize("script,args", [("thor_s3_nt.sh", ["h"]), ("thor_s3_eq.sh", ["h"]), ("thor_s3_sample.sh", ["h"]), ("thor_s3_d1.sh", ["h"]), ("thor_s3_eqhf.sh", [])], ids=lambda x: x if isinstance(x, str) else "")
def test_ZZREFUSE_bad_train_seed(fake, script, args):
    before = snap(fake)
    r = run(fake, script, *args, "7", "21837")
    assert r.returncode == 9 and "ZZREFUSE_bad_train_seed" in r.stdout and "start " not in r.stdout.replace("usage", ""), r.stdout[-200:]
    assert snap(fake) == before


def test_ZZREFUSE_bad_step(fake):
    before = snap(fake)
    r = run(fake, "thor_s3_sample.sh", "h", "0", "999")
    assert r.returncode == 9 and "ZZREFUSE_bad_step" in r.stdout and snap(fake) == before


# ---- 11. the C-EQ runner (no go, no run-finished check): its own input breaks; the second trainer check; live "creates nothing" stops; the tree installer's other branches ---------------------------
EQ_BREAKS = [("ZZREFUSE_arm_tree_pin", _moved_pin), ("ZZREFUSE_no_tree_tar", _tree_gone), ("ZZREFUSE_arm_batt", _batt_differs), ("ZZREFUSE_arm_batt", _batt_repoint)]


@pytest.mark.parametrize("marker,mk", EQ_BREAKS, ids=[f"{m}-{i}-thor_s3_eq-h" for i, (m, _) in enumerate(EQ_BREAKS)])
def test_RED_each_broken_arm_input_is_refused_by_its_own_name_eq(fake, marker, mk):
    mk(EQ_H)(fake)
    out = refusals(dry(fake, EQ_H).stdout)
    assert marker in out, (marker, out)


def test_ZZREFUSE_arm_batt_thor_s3_eq_h_base_battery_lacks_the_repoint_script(fake):
    P(fake, "code", "batt", "r8_repoint.py").unlink()
    assert "ZZREFUSE_arm_batt" in refusals(dry(fake, EQ_H).stdout)


def test_ZZREFUSE_missing_input_thor_s3_eq_h(fake):
    P(fake, "navtest_read", "prep", "smoke20_tokens.json").unlink()
    assert any(m.startswith("ZZREFUSE_missing") for m in refusals(dry(fake, EQ_H).stdout))


@pytest.mark.parametrize("script", ["thor_s3_nt.sh", "thor_s3_eq.sh", "thor_s3_sample.sh", "thor_s3_d1.sh", "thor_s3_mech.sh", "thor_s3_eqhf.sh", "thor_run_queue3.sh"])
def test_ZZREFUSE_trainer_running_is_checked_again_after_the_prep_static_pin(fake, script):
    """The second tq_trainer_check (after the long prep, before the GPU work) can only fire when a trainer appears mid-run, which a fake root cannot stage: pinned statically (deleting it lowers the count)."""
    t = open(fake / "kit" / script, encoding="utf-8").read()          # the FAKE copy: a mutation lands there
    n = sum(1 for ln in t.splitlines() if not ln.lstrip().startswith("#") and re.search(r"(?<![\w-])tq_trainer_check(?![\w(])", ln))
    assert n >= (1 if script == "thor_run_queue3.sh" else 2), (script, n)


@pytest.mark.parametrize("spec", [NT_H, SA_H, D1_F], ids=rid)
def test_ZZREFUSE_missing_ckpt_live_stops_before_anything_is_created(fake, spec):
    runp(fake, spec).joinpath("ckpt_ema_21837.pt").unlink()
    before = snap(fake)
    r = run(fake, spec[0], *spec[1:])
    assert live_refusals(r.stdout)[:1] == ["ZZREFUSE_missing_ckpt"] and r.returncode == 10 and snap(fake) == before, (live_refusals(r.stdout), r.returncode)


def test_ZZREFUSE_no_tree_tar_when_the_blob_list_is_missing_thor_s3_sample(fake):
    tiny_tree.ovr = P(fake, "code", f"tree_r10_r10s3h_{C.C12}", "stack", "ops", "refcv8nt_eval_remap_thor.json").read_bytes()
    shutil.rmtree(P(fake, "code", f"tree_r10_r10s3h_{C.C12}"))
    tar = tiny_tree(fake, "h")
    (fake / "kit" / "blobs" / f"r10s3h_{C.C12}_tree_blobs.tsv").unlink()
    before = snap(fake)
    r = run(fake, "thor_s3_sample.sh", "h", "0", "21837")
    assert live_refusals(r.stdout) == ["ZZREFUSE_no_tree_tar"] and r.returncode == 10 and snap(fake) == before, (r.returncode, r.stdout[-300:])


def test_ZZREFUSE_tree_blob_when_the_tarball_does_not_extract(fake):
    tiny_tree.ovr = P(fake, "code", f"tree_r10_r10s3h_{C.C12}", "stack", "ops", "refcv8nt_eval_remap_thor.json").read_bytes()
    shutil.rmtree(P(fake, "code", f"tree_r10_r10s3h_{C.C12}"))
    tar = tiny_tree(fake, "h")
    tar.write_bytes(b"not a gzip tar\n")
    wr(str(tar) + ".sha256", hashlib.sha256(tar.read_bytes()).hexdigest() + "  " + tar.name + "\n")
    r = run(fake, "thor_s3_sample.sh", "h", "0", "21837")
    assert "ZZREFUSE_tree_blob extract failed" in r.stdout and r.returncode == 11 and len(live_refusals(r.stdout)) == 1, r.stdout[-300:]


# ---- D-S3-KITX2READ-1: the mechanism check refuses BEFORE any roll when the file xtac_read.py loads at step 6 is not in the kit ------------------------------------------------
X2_FILES = ("2026-12-02-nt-a1-navtest-read/code/x2_read.py", "2026-12-02-nt-a1-navtest-read/code/nt_decide_rules.py")


def test_the_mechanism_check_dry_run_passes_with_x2_read_in_the_kit(fake):
    for f in X2_FILES:
        assert (fake / "kit" / f).is_file(), f
    assert refusals(dry(fake, MECH).stdout) == []


@pytest.mark.parametrize("f", X2_FILES, ids=["x2_read", "nt_decide_rules"])
def test_RED_the_mechanism_check_refuses_when_x2_read_or_its_rules_are_not_in_the_kit(fake, f):
    (fake / "kit" / f).unlink()
    r = dry(fake, MECH)
    assert "ZZREFUSE_missing_input" in refusals(r.stdout), r.stdout[-400:]
    assert any(f in ln for ln in r.stdout.splitlines() if "REFUSE" in ln), r.stdout[-400:]


def test_RED_the_paths_check_reports_a_missing_x2_read(fake):
    p = fake / "kit" / X2_FILES[0]
    ok = C.subprocess.run([C.BASH, (fake / "kit" / "thor_paths_check3.sh").as_posix()], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env={**os.environ, "THOR_KIT": (fake / "kit").as_posix()}).stdout
    assert "OK" in "".join(l for l in ok.splitlines() if l.endswith("x2_read.py"))
    p.unlink()
    bad = C.subprocess.run([C.BASH, (fake / "kit" / "thor_paths_check3.sh").as_posix()], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env={**os.environ, "THOR_KIT": (fake / "kit").as_posix()}).stdout
    assert any(l.startswith("MISSING") and l.endswith("x2_read.py") for l in bad.splitlines()), bad[-500:]
