"""MM ruling D10: OPT-IN admission of a PI-STOPPED S2 run (R10-WPS) for a DIAGNOSTIC read. Stand-in data only; NOT A RESULT.

The unit tests drive ``r10_read.run_record`` / ``stamp_stopped`` directly (they need no A1 instruments). The ``e2e_`` tests drive ``r10_read.read`` and are SKIPPED when A1's pinned
instruments are not in the export (the same condition under which every ``read()`` test of test_r10_read.py fails on such an export)."""
import copy
import hashlib
import json
import os

import pytest

import r10_read as R
import standin as S

ARM = "r10wps"
RUN = "nt-r10wps-s0"
STEP = 21837
EMA = b"ema-standin-bytes"
EMA_MD5 = hashlib.md5(EMA).hexdigest()
REASON = 'PI ruling 2026-12-11, verbatim "1 stop": the dose controller is projected INVALID-DOSE'
_n = [0]


@pytest.fixture(autouse=True)
def _no_ambient_optin(monkeypatch):
    monkeypatch.delenv(R.ADMIT_ENV, raising=False)


@pytest.fixture(scope="module")
def mod_tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("d10")


def make(mod_tmp, *, stopped=True, st_arm=RUN, last=21851, reason=REASON, st_md5=EMA_MD5, pin_md5=EMA_MD5, zg="PASS", zg_file=True, done=False, no_summary=True, stopped_flag=True,
         pin_lines=1, pin_file=True):
    """A stand-in R10-WPS run folder in the state the PI-stopped run is in (metrics to 21,851, no done summary), the kit's md5 list, and the minting gate's G-LIVE."""
    _n[0] += 1
    root = os.path.join(str(mod_tmp), f"s{_n[0]}")
    p = S.build(root, arm=ARM)
    rd = p["run_dir"]
    rows = [json.loads(ln) for ln in open(os.path.join(rd, "metrics.jsonl"), encoding="utf-8").read().splitlines()]
    with open(os.path.join(rd, "metrics.jsonl"), "w", encoding="utf-8") as f:     # the run was stopped: no row past 21,851
        for r in rows:
            if r.get("step", 0) <= 21851:
                f.write(json.dumps(r) + "\n")
    if no_summary:
        os.remove(os.path.join(rd, "zerograd_gate.json"))       # the supervisor never wrote its record for a stopped run
        os.remove(os.path.join(rd, "summary.json"))
    elif not done:
        json.dump({"done": False, "arm": RUN, "final_step": 21851}, open(os.path.join(rd, "summary.json"), "w"))
    if done and not no_summary:
        pass                                                      # the stand-in summary is already done: true, final_step 24956
    if stopped:
        json.dump({"stopped": stopped_flag, "arm": st_arm, "stopped_utc": "2026-12-11T10:00:00Z", "last_logged_step": last, "reason": reason,
                   "md5": {f"ckpt_ema_{STEP}.pt": st_md5, "ckpt_21837.pt": "da475020" + "0" * 24}, "manifest": "m", "note": "n", "order": "o"}, open(os.path.join(rd, "STOPPED.json"), "w"))
    if zg_file:
        json.dump({"gate": "zerograd_gate", "verdict": zg, "offenders": [], "allowed": []}, open(os.path.join(rd, "zerograd_gate_stopped.json"), "w"))
    md5l = os.path.join(root, f"r10_md5_{ARM}.txt")
    if pin_file:
        ls = [f"{pin_md5}  /workspace/r8ns/nt/runs/{RUN}/ckpt_ema_{STEP}.pt"] * pin_lines if pin_lines else []
        ls.append("0" * 32 + f"  /workspace/r8ns/nt/runs/{RUN}/config.json")
        open(md5l, "w", encoding="utf-8").write("\n".join(ls) + "\n")
    p["md5_list"] = md5l
    return p


def glive_of(p):
    return R.load_glive(p["glive_json"], p["glive_metrics"], R.ARMS[ARM])


def admit_of(p, **kw):
    a = {"arm": ARM, "read_step": STEP, "selection_step": STEP, "md5_list": p["md5_list"]}
    a.update(kw)
    return a


def rec(p, **kw):
    return R.run_record(p["run_dir"], R.ARMS[ARM], glive_of(p), admit_of(p, **kw))


# ---- GREEN -------------------------------------------------------------------------------------------------------------------------------
def test_GREEN_stopped_run_with_the_opt_in_is_admitted_and_the_verdict_is_diagnostic_only(mod_tmp):
    p = make(mod_tmp)
    r = rec(p)
    assert r["run_state"] == "STOPPED_BY_PI" and r["summary_done"] is False and r["final_step"] is None
    assert r["stopped"]["reason"] == REASON and r["stopped"]["ema_md5"] == EMA_MD5 and r["stopped"]["last_logged_step"] == 21851
    assert r["stopped"]["last_metrics_step"] == 21500 and r["stopped"]["md5_pin_source"]["sha256"] == R._sha256(p["md5_list"])
    assert r["zerograd_status"] == "PASS" and r["fail_build"]["fail_build"] is False
    assert r["dose"]["status"] == "OK" and r["dose"]["invalid_dose"] is False        # the dose clause RAN, on the rows that exist
    assert set(r["files"]) == {"metrics.jsonl", "STOPPED.json", "zerograd_gate_stopped.json"}
    res = {"presentable": True, "status": "OK"}
    R.stamp_stopped(res, r)
    assert res["run_state"] == "STOPPED_BY_PI" and res["diagnostic_only"] is True and res["stopped_reason"] == REASON and res["presentable"] is False
    assert "NOT a lever verdict" in res["diagnostic_note"]


def test_the_stopped_runs_dose_clause_still_decides_INVALID_DOSE(mod_tmp):
    p = make(mod_tmp)
    rows = [json.loads(ln) for ln in open(os.path.join(p["run_dir"], "metrics.jsonl"), encoding="utf-8").read().splitlines()]
    for r in rows:
        if "dose_r10_wps_share" in r:
            r["dose_r10_wps_share"] = 0.40       # far outside the band [0.05, 0.15]
    with open(os.path.join(p["run_dir"], "metrics.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    assert rec(p)["dose"]["invalid_dose"] is True


def test_stamp_stopped_is_a_no_op_for_a_finished_run(mod_tmp):
    p = make(mod_tmp, stopped=False, no_summary=False, done=True)
    r = R.run_record(p["run_dir"], R.ARMS[ARM], glive_of(p))
    res = {"presentable": True, "status": "OK"}
    before = copy.deepcopy(res)
    R.stamp_stopped(res, r)
    assert res == before and "run_state" not in r


# ---- the opt-in ----------------------------------------------------------------------------------------------------------------------------
def test_the_opt_in_is_the_env_var_or_the_flag_and_nothing_else(monkeypatch):
    assert R.ADMIT_ENV == "R10_ADMIT_STOPPED"
    assert R.admit_stopped_requested({}) is False and R.admit_stopped_requested({"admit_stopped": False}) is False
    assert R.admit_stopped_requested({"admit_stopped": True}) is True
    for v in ("0", "", "true", "yes"):
        monkeypatch.setenv(R.ADMIT_ENV, v)
        assert R.admit_stopped_requested({}) is False
    monkeypatch.setenv(R.ADMIT_ENV, "1")
    assert R.admit_stopped_requested({}) is True


def test_REFUSED_without_the_opt_in_a_stopped_run_is_refused_as_today(mod_tmp):
    p = make(mod_tmp)
    with pytest.raises(R.R10Refusal, match="run record missing"):
        R.run_record(p["run_dir"], R.ARMS[ARM], glive_of(p))


def test_UNCHANGED_a_finished_run_reads_byte_identical_with_and_without_the_opt_in(mod_tmp):
    p = make(mod_tmp, stopped=False, no_summary=False, done=True)
    a = R.run_record(p["run_dir"], R.ARMS[ARM], glive_of(p))
    b = R.run_record(p["run_dir"], R.ARMS[ARM], glive_of(p), admit_of(p, md5_list=""))
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    assert a["summary_done"] is True and a["final_step"] == S.FINAL and "run_state" not in a and "stopped" not in a


def test_a_finished_run_that_is_not_final_is_still_refused_under_the_opt_in(mod_tmp):
    p = make(mod_tmp, stopped=False, no_summary=False, done=True)
    json.dump({"done": True, "final_step": 20000}, open(os.path.join(p["run_dir"], "summary.json"), "w"))
    with pytest.raises(R.R10Refusal, match="not finished"):
        rec(p)


# ---- REFUSALS, one test each ---------------------------------------------------------------------------------------------------------------
def test_REFUSED_last_logged_step_below_the_read_step(mod_tmp):
    with pytest.raises(R.R10Refusal, match="last_logged_step 21836 < the read step 21837"):
        rec(make(mod_tmp, last=21836))


def test_REFUSED_stopped_json_arm_mismatch(mod_tmp):
    with pytest.raises(R.R10Refusal, match="is not the arm read"):
        rec(make(mod_tmp, st_arm="nt-r10scr-s0"))


def test_REFUSED_reason_not_a_PI_ruling(mod_tmp):
    with pytest.raises(R.R10Refusal, match="reason does not start 'PI ruling'"):
        rec(make(mod_tmp, reason="the agent decided to stop it"))


def test_REFUSED_ema_md5_differs_from_the_kits_pin(mod_tmp):
    with pytest.raises(R.R10Refusal, match="!= the kit's pinned"):
        rec(make(mod_tmp, st_md5="1" * 32))


def test_REFUSED_the_pin_is_read_from_the_kit_list_not_from_a_constant(mod_tmp):
    p = make(mod_tmp, pin_md5="2" * 32)                     # STOPPED.json says EMA_MD5, the kit's list pins another value
    with pytest.raises(R.R10Refusal, match="!= the kit's pinned " + "2" * 32):
        rec(p)


@pytest.mark.parametrize("kw,frag", [(dict(pin_file=False), "no md5 list"), (dict(pin_lines=0), "carries 0 line"), (dict(pin_lines=2), "carries 2 line")])
def test_REFUSED_no_unique_pin_in_the_kit_md5_list(mod_tmp, kw, frag):
    with pytest.raises(R.R10Refusal, match=frag):
        rec(make(mod_tmp, **kw))


def test_REFUSED_zerograd_gate_stopped_verdict_FAIL(mod_tmp):
    with pytest.raises(R.R10Refusal, match="verdict 'FAIL' != 'PASS'"):
        rec(make(mod_tmp, zg="FAIL"))


def test_REFUSED_zerograd_gate_stopped_missing(mod_tmp):
    with pytest.raises(R.R10Refusal, match="zerograd_gate_stopped.json missing"):
        rec(make(mod_tmp, zg_file=False))


def test_REFUSED_zerograd_gate_stopped_without_a_verdict(mod_tmp):
    p = make(mod_tmp)
    json.dump({"gate": "zerograd_gate", "offenders": []}, open(os.path.join(p["run_dir"], "zerograd_gate_stopped.json"), "w"))
    with pytest.raises(R.R10Refusal, match="verdict None != 'PASS'"):
        rec(p)


def test_REFUSED_done_summary_AND_stopped_json_is_ambiguous(mod_tmp):
    with pytest.raises(R.R10Refusal, match="AMBIGUOUS"):
        rec(make(mod_tmp, no_summary=False, done=True))


def test_REFUSED_stopped_flag_not_true(mod_tmp):
    with pytest.raises(R.R10Refusal, match="does not say stopped: true"):
        rec(make(mod_tmp, stopped_flag=False))


def test_REFUSED_no_stopped_json_and_no_done_summary_means_nothing_to_admit(mod_tmp):
    with pytest.raises(R.R10Refusal, match="nothing to admit"):
        rec(make(mod_tmp, stopped=False))


def test_REFUSED_a_not_done_summary_without_stopped_json_is_refused(mod_tmp):
    with pytest.raises(R.R10Refusal, match="nothing to admit"):
        rec(make(mod_tmp, stopped=False, no_summary=False))


def test_REFUSED_read_step_is_not_the_selections_chosen_step(mod_tmp):
    with pytest.raises(R.R10Refusal, match="chosen_step"):
        rec(make(mod_tmp), selection_step=24956)


# ---- the generator and the scripts -------------------------------------------------------------------------------------------------------
def test_stopped_items_list_swaps_exactly_the_last_two_run_record_files_and_the_default_list_is_unchanged():
    import build_r10_scripts as BS
    KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    gen = BS.build_all_items()
    for name, text in gen.items():                                   # --check semantics: the files on disk equal the generator's output
        assert open(os.path.join(KIT, name), "rb").read() == text.encode("utf-8"), name
    d, s = gen["thor/r10wps_items.tsv"].splitlines(), gen["thor/r10wps_items_stopped.tsv"].splitlines()
    assert len(d) == len(s) == 10 and d[:2] == s[:2] and d[4:] == s[4:]
    assert [ln.split("\t")[2].rsplit("/", 1)[1] for ln in d[2:4]] == ["summary.json", "zerograd_gate.json"]
    assert [ln.split("\t")[2].rsplit("/", 1)[1] for ln in s[2:4]] == ["STOPPED.json", "zerograd_gate_stopped.json"]
    assert sorted(gen) == ["thor/r10bev_items.tsv", "thor/r10scr_items.tsv", "thor/r10wps_items.tsv", "thor/r10wps_items_stopped.tsv"]


def test_pod_and_pull_scripts_carry_the_same_opt_in_and_stay_LF():
    KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    for f in ("pod/pod_r10_nt.sh", "dev/r10_pull_read.sh"):
        raw = open(os.path.join(KIT, f), "rb").read()
        assert b"\r\n" not in raw and b"R10_ADMIT_STOPPED" in raw, f
    pod = open(os.path.join(KIT, "pod", "pod_r10_nt.sh"), encoding="utf-8").read()
    assert "ZZREFUSE_stopped_and_done" in pod and 'zerograd_gate_stopped.json' in pod
    pull = open(os.path.join(KIT, "dev", "r10_pull_read.sh"), encoding="utf-8").read()
    assert "--admit-stopped --md5-list" in pull and "zerograd_gate_stopped.json" in pull


# ---- end to end through read() (needs A1's pinned instruments; skipped on an export that lacks them) ---------------------------------------
def _a1_present():
    code = os.environ.get("A1READ_CODE", "")
    return bool(code) and os.path.exists(os.path.join(code, "x2_read.py"))


e2e = pytest.mark.skipif(not _a1_present(), reason="A1's pinned instruments (A1READ_CODE/x2_read.py, navsim_ci) are not in this export")


def _stopped_over(mod_tmp, **kw):
    """(fix, spec_over): turn the finished stand-in run folder into the stopped one (files copied from a ``make`` run) and opt in."""
    q = make(mod_tmp, **kw)

    def fix(paths):
        for f in ("metrics.jsonl", "STOPPED.json", "zerograd_gate_stopped.json"):
            if os.path.exists(os.path.join(q["run_dir"], f)):
                open(os.path.join(paths["run_dir"], f), "wb").write(open(os.path.join(q["run_dir"], f), "rb").read())
        for f in ("summary.json", "zerograd_gate.json"):
            if os.path.exists(os.path.join(paths["run_dir"], f)):
                os.remove(os.path.join(paths["run_dir"], f))
    return fix, {"admit_stopped": True, "md5_list": q["md5_list"]}


@e2e
def test_e2e_stopped_read_carries_run_state_and_is_not_presentable(mod_tmp):
    import test_r10_read as T
    fix, over = _stopped_over(mod_tmp)
    v, _ = T.run(mod_tmp, arm=ARM, fix=fix, spec_over=over)
    assert v["run_state"] == "STOPPED_BY_PI" and v["diagnostic_only"] is True and v["presentable"] is False and v["stopped_reason"] == REASON


@e2e
def test_e2e_without_the_opt_in_the_same_stopped_folder_is_refused(mod_tmp):
    import test_r10_read as T
    fix, over = _stopped_over(mod_tmp)
    with pytest.raises(R.R10Refusal, match="run record missing"):
        T.run(mod_tmp, arm=ARM, fix=fix)


@e2e
def test_e2e_a_finished_run_reads_identical_with_and_without_the_opt_in(mod_tmp):
    import test_r10_read as T
    a, _ = T.run(mod_tmp, arm=ARM)
    b, _ = T.run(mod_tmp, arm=ARM, spec_over={"admit_stopped": True, "md5_list": ""})
    drop = lambda v: {k: x for k, x in v.items() if k not in ("inputs",)}      # noqa: E731  (the stand-in paths differ per call)
    assert json.dumps(drop(a), sort_keys=True, default=str).count("STOPPED") == 0 and a["outcome"] == b["outcome"] and a["presentable"] == b["presentable"] and "run_state" not in b
