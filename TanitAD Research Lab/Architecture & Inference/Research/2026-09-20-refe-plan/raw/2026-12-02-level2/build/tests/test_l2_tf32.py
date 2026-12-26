"""AMENDMENT 2 (AMENDMENT_2_LEVEL2.md): the `--tf32 {on,off}` flag on l2_repro / l2_train (train + oof), its G-DVB check and regression arm, the ordered precision picker (a)-(d).  CPU, tiny."""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "gate_stage"))
sys.path.insert(0, str(HERE))
import pytest
import torch

import l2_common as C
import l2_gate as G
import l2_repro as R
import l2_train as T
from test_l2_gate import argv_for, dvb, env, run          # noqa: F401  (env is a fixture)
from test_l2_oof import per_token_inputs, trained         # noqa: F401  (trained is a fixture)

_spec = importlib.util.spec_from_file_location("l2_argv_tool", HERE.parents[1] / "chain" / "l2_argv_tool.py")
AT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AT)

OFF = {"cudnn_allow_tf32": False, "matmul_allow_tf32": False}
ON = {"cudnn_allow_tf32": True, "matmul_allow_tf32": False}


# ------------------------------------------------------------------------------------------ the flag itself
def test_apply_sets_both_torch_flags_and_reads_back():
    assert C.apply_tf32("off") == OFF
    assert (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32) == (False, False)
    assert C.apply_tf32("on") == ON and C.read_tf32() == ON
    with pytest.raises(SystemExit):
        C.apply_tf32("auto")


def test_flag_is_required_with_no_default_everywhere():
    base = argv_for({"idx": "x"}, "o")
    i = base.index("--tf32")
    with pytest.raises(SystemExit):
        T.build_train_parser().parse_args(base[:i] + base[i + 2:])
    assert T.build_train_parser().parse_args(base).tf32 == "off"
    with pytest.raises(SystemExit):
        T.build_train_parser().parse_args(base[:i] + ["--tf32", "auto"] + base[i + 2:])
    oof = ["--runs", "r", "--index", "i", "--ckpt", "c", "--ckpt-sha256", "s", "--calib-table", "t", "--out", "o", "--trunk-precision", "fp32", "--scorer-precision", "fp32", "--device", "cpu",
           "--calib", "baked", "--oof-batch", "4", "--io-threads", "1", "--oof-steps", "0"]
    with pytest.raises(SystemExit):
        T.build_oof_parser().parse_args(oof)
    assert T.build_oof_parser().parse_args(oof + ["--tf32", "on"]).tf32 == "on"
    rep = ["--index", "i", "--ckpt", "c", "--ckpt-sha256", "s", "--calib-table", "t", "--out", "o", "--device", "cpu", "--calib", "baked", "--trunk-precision", "fp32", "--scorer-precision", "fp32",
           "--n-tokens", "6", "--batch", "4"]
    with pytest.raises(SystemExit):
        R.main(rep)                                                                      # argparse refuses before anything is built


# ------------------------------------------------------------------------------------------ trainer: ORDER, built record, G-DVB
def _capture(monkeypatch):
    """Record the flags torch holds at the two moments that matter: when the model is BUILT (load_c1) and at the FIRST trunk forward."""
    seen = {}
    real_load, real_fwd = C.load_c1, C.trunk_visual_ctx

    def load(*a, **k):
        seen.setdefault("at_build", C.read_tf32())
        return real_load(*a, **k)

    def fwd(*a, **k):
        seen.setdefault("at_first_forward", C.read_tf32())
        return real_fwd(*a, **k)
    monkeypatch.setattr(C, "load_c1", load)
    monkeypatch.setattr(C, "trunk_visual_ctx", fwd)
    return seen


def test_trainer_applies_tf32_before_the_build_and_the_first_forward(env, monkeypatch):
    seen = _capture(monkeypatch)
    out, argv = run(env, "o_ok", monkeypatch, mode="smoke", arms="s0")
    assert seen["at_build"] == OFF and seen["at_first_forward"] == OFF
    assert json.load(open(out / "built.json"))["tf32_applied"] == OFF


def test_late_application_is_caught_by_this_test(env, monkeypatch):
    """MUTATION: the arm applies TF32 AFTER the model build.  The same assertions as above must FAIL (the flags at build time are the torch defaults)."""
    seen = _capture(monkeypatch)
    run(env, "o_late", monkeypatch, arm="l2_tf32_late", mode="smoke", arms="s0")
    assert seen["at_build"] != OFF, "the apply-before-build test could not see a late application"
    assert seen["at_first_forward"] == OFF                                               # (late, but before the first forward: only the BUILD moment distinguishes it)


def test_dvb_green_on_the_unmodified_trainer_and_red_on_its_regression_arm(env, monkeypatch):
    out, argv = run(env, "d_ok", monkeypatch)
    assert dvb(env, out, argv) == []
    b = json.load(open(out / "built.json"))
    assert b["tf32"] == "off" and b["tf32_applied"] == OFF
    out2, argv2 = run(env, "d_flip", monkeypatch, arm="l2_tf32_flipped")
    r = dvb(env, out2, argv2)
    assert any("G-DVB tf32" in x for x in r), r                                          # the opposite mode was applied: built flags != what --tf32 off means
    assert json.load(open(out2 / "built.json"))["tf32_applied"] == ON


def test_dvb_catches_an_argv_that_disagrees_with_the_built_flags(env, monkeypatch):
    out, argv = run(env, "d_argv", monkeypatch)
    a2 = list(argv)
    a2[a2.index("--tf32") + 1] = "on"
    r = dvb(env, out, a2)
    assert any("tf32" in x for x in r), r


def test_the_gate_registers_the_flag():
    prof = G.profiles()["refe_l2_s0red"]
    assert "--tf32" in prof["required_flags"] and prof["required_flags"]["--tf32"] is None      # required in the argv, value free (the picker decides it)
    assert G.DVB["tf32"] == "built"


def test_oof_records_the_applied_flags(trained, monkeypatch):
    seen = _capture(monkeypatch)
    out = trained["tmp"] / "oof_tf32"
    monkeypatch.setattr(T, "make_get_inputs", lambda pool, hw, calib, mode, threads: per_token_inputs(trained["model"]))
    argv = ["oof", "--runs", str(trained["run"]), "--index", str(trained["idx"]), "--ckpt", "d.pt", "--ckpt-sha256", "0" * 64, "--calib-table", "d.json", "--calib", "baked", "--oof-batch", "3",
            "--oof-steps", "0,4", "--trunk-precision", "fp32", "--scorer-precision", "fp32", "--tf32", "off", "--io-threads", "1", "--device", "cpu", "--out", str(out)]
    assert T.main(argv) == 0
    m = json.load(open(out / "oof_meta.json"))
    assert m["tf32"] == "off" and m["tf32_applied"] == OFF and m["oof_batch"] == 3
    assert seen["at_build"] == OFF and seen["at_first_forward"] == OFF


# ------------------------------------------------------------------------------------------ CTRL-REPRO
@pytest.fixture()
def repro_env(env, monkeypatch):
    """Tiny model + synthetic pool; l2_repro.main runs for real (the synthetic cached logits are not this model's, so the bar FAILS: that is not what these tests read)."""
    return env


def _repro(env, monkeypatch, tmp, *extra, declared=("bf16", "fp32", "on", "4")):
    out = tmp / "ctrl_repro.json"
    seen = _capture(monkeypatch)
    rc = R.main(["--index", str(env["idx"]), "--ckpt", "d.pt", "--ckpt-sha256", "0" * 64, "--calib-table", "d.json", "--calib", "baked", "--trunk-precision", declared[0], "--scorer-precision", declared[1],
                 "--tf32", declared[2], "--n-tokens", "6", "--batch", declared[3], "--device", "cpu", "--out", str(out), *extra])
    return rc, json.load(open(out)), seen


def test_repro_sweep_measures_all_four_settings_and_records_read_back_flags(repro_env, monkeypatch):
    rc, j, seen = _repro(repro_env, monkeypatch, repro_env["tmp"], "--sweep")
    keys = [R.combo_key(*s) for s in R.SETTINGS]
    assert list(j["combos"]) == keys == ["trunk_bf16_scorer_fp32_tf32on_b4", "trunk_fp32_scorer_fp32_tf32on_b4", "trunk_fp32_scorer_fp32_tf32off_b4", "trunk_fp32_scorer_fp32_tf32off_b1"]
    for k, want_tf, want_b in zip(keys, ("on", "on", "off", "off"), (4, 4, 4, 1)):
        c = j["combos"][k]
        assert c["tf32"] == want_tf and c["batch"] == want_b
        assert c["tf32_applied"] == c["tf32_applied_after"] == (ON if want_tf == "on" else OFF)       # READ BACK from torch.backends, not echoed
    assert j["declared"] == {"trunk_precision": "bf16", "scorer_precision": "fp32", "tf32": "on", "batch": 4}
    assert j["tf32_applied_at_start"] == ON
    assert seen["at_build"] == ON                                                         # applied at process start, before the model was built


def test_repro_declared_off_applies_off_before_the_build_and_does_not_duplicate_a_setting(repro_env, monkeypatch):
    rc, j, seen = _repro(repro_env, monkeypatch, repro_env["tmp"], "--sweep", declared=("fp32", "fp32", "off", "1"))
    assert seen["at_build"] == OFF and seen["at_first_forward"] == OFF                    # declared first: its own mode governs the build and the first forward
    assert list(j["combos"])[0] == "trunk_fp32_scorer_fp32_tf32off_b1" and len(j["combos"]) == 4
    assert j["tf32_applied_at_start"] == OFF


def test_repro_without_sweep_measures_only_the_declared_setting(repro_env, monkeypatch):
    rc, j, _ = _repro(repro_env, monkeypatch, repro_env["tmp"])
    assert list(j["combos"]) == ["trunk_bf16_scorer_fp32_tf32on_b4"]


# ------------------------------------------------------------------------------------------ the precision picker
def _report(tmp, passes, *, unchanged=True, legacy=False):
    mk = lambda p: {"pass": bool(p), "argmax_agg32_agreement": 0.995 if p else 0.5, "median_max_abs_dlogit": 0.001 if p else 0.5}
    combos = {AT.combo_key(*s): mk(p) for s, p in zip(AT.ORDER, passes)}
    if legacy:                                                                            # the Amendment 1 report: two settings, keys without TF32 / batch
        combos = {"trunk_bf16_scorer_fp32": mk(passes[0]), "trunk_fp32_scorer_fp32": mk(passes[1])}
    f = tmp / "r.json"
    f.write_text(json.dumps({"combos": combos, "trunk_unchanged": unchanged, "declared": {"trunk_precision": "bf16", "scorer_precision": "fp32"}}), encoding="utf-8")
    return f


def _pick(tmp, passes, capsys, **kw):
    out = tmp / "PRECISION.json"
    rc = AT.cmd_precision(str(_report(tmp, passes, **kw)), str(out))
    return rc, json.loads(out.read_text(encoding="utf-8")), capsys.readouterr().out


def test_picker_order_is_the_amendments_and_matches_l2_repro():
    assert tuple(AT.ORDER) == tuple(R.SETTINGS)
    assert all(AT.combo_key(*s) == R.combo_key(*s) for s in AT.ORDER)


@pytest.mark.parametrize("passes,want", [((1, 0, 0, 0), ("bf16", "fp32", "on", 4, "a")), ((1, 1, 1, 1), ("bf16", "fp32", "on", 4, "a")), ((0, 1, 1, 1), ("fp32", "fp32", "on", 4, "b")),
                                         ((0, 0, 1, 0), ("fp32", "fp32", "off", 4, "c")), ((0, 0, 1, 1), ("fp32", "fp32", "off", 4, "c")), ((0, 0, 0, 1), ("fp32", "fp32", "off", 1, "d"))])
def test_picker_takes_the_first_passing_setting_in_list_order(tmp_path, capsys, passes, want):
    rc, doc, out = _pick(tmp_path, passes, capsys)
    assert rc == 0 and "ZZL2_PRECISION_OK" in out
    got = (doc["trunk_precision"], doc["scorer_precision"], doc["tf32"], doc["batch"], doc["setting"])
    assert got == want
    assert doc["chosen"] == {"trunk_precision": want[0], "scorer_precision": want[1], "tf32": want[2], "batch": want[3]}


def test_picker_is_invalid_when_none_passes(tmp_path, capsys):
    rc, doc, out = _pick(tmp_path, (0, 0, 0, 0), capsys)
    assert rc == 3 and "ZZL2_PRECISION_NONE" in out and doc["chosen"] is None and "tf32" not in doc


def test_picker_is_invalid_when_the_trunk_changed(tmp_path, capsys):
    rc, doc, out = _pick(tmp_path, (0, 0, 0, 1), capsys, unchanged=False)
    assert rc == 3 and doc["chosen"] is None


def test_picker_reads_an_amendment_1_report(tmp_path, capsys):
    rc, doc, _ = _pick(tmp_path, (0, 1, 0, 0), capsys, legacy=True)                       # legacy keys mean TF32 on, batch 4
    assert rc == 0 and (doc["setting"], doc["tf32"], doc["batch"]) == ("b", "on", 4)
    rc, doc, out = _pick(tmp_path, (0, 0, 0, 0), capsys, legacy=True)                     # the real Amendment 1 outcome: (a) and (b) both fail, (c) and (d) were never measured -> INVALID
    assert rc == 3 and doc["seen"]["(c) fp32/fp32/tf32off/b4"] is None


def test_picker_refuses_a_record_whose_own_tf32_or_batch_disagrees(tmp_path, capsys):
    f = _report(tmp_path, (0, 0, 1, 0))
    r = json.loads(f.read_text(encoding="utf-8"))
    r["combos"][AT.combo_key("fp32", "fp32", "off", 4)]["tf32"] = "on"                    # a record that says it was measured with TF32 on cannot be read as setting (c)
    f.write_text(json.dumps(r), encoding="utf-8")
    assert AT.cmd_precision(str(f), str(tmp_path / "P.json")) == 3


def test_argv_for_carries_the_chosen_tf32(tmp_path, capsys):
    _pick(tmp_path, (0, 0, 1, 0), capsys)
    a = AT.argv_for("s0red", "RUN", str(tmp_path / "PRECISION.json"))
    assert a[a.index("--tf32") + 1] == "off" and a[a.index("--trunk-precision") + 1] == "fp32"
    f = tmp_path / "old.json"
    f.write_text(json.dumps({"chosen": {"trunk_precision": "fp32", "scorer_precision": "fp32"}}), encoding="utf-8")
    with pytest.raises(KeyError):
        AT.argv_for("s0red", "RUN", str(f))                                               # a PRECISION.json without tf32 never silently defaults
    ns = T.build_train_parser().parse_args(a)
    assert ns.tf32 == "off" and G.profile_name_for_argv(a) == "refe_l2_s0red"
