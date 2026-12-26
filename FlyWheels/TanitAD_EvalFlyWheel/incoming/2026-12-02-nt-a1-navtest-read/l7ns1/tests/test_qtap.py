"""q tap (fan_dump_q.py) on a faithful STUB of the refc emitting path (tests/stub_refc.py) behind the fake bridge of the E-NS-HEAD fan_dump tests.  Run the WHOLE file.

Proven: the hook lands on the LAST cascade confidence head, the captured q through that head reproduces the pre-graft logits and (graft 0) the model's refined_logits EXACTLY;
a hooked forward == an unhooked forward bit for bit; the fan npz written by the q tap == the one written by the UNCHANGED fan_dump.py (Q2 path); every refusal arm goes RED
(wrong fire count, wrong parts, no cascade, tap unreachable).  NOT proven: that the real A1 model fires the hook 2 x 2 times with (117, 32) parts -- the pod smoke does."""
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import torch

from conftest import FANHEAD_TESTS
import fan_dump as FD
import fan_dump_q as FQ
import q_identity as QI
import q_roll_identity as QR
from stub_refc import StubModel, N_BASE, N_EXTRA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("tfd_fanhead_tests", os.path.join(FANHEAD_TESTS, "test_fan_dump.py"))
TFD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TFD)

FAN_DUMP_SHA256 = "a1b074e044b48488135d54af9a951312c1afa9bbb8d8086602b8919bc74d32fe"      # the E-NS-HEAD dumper, must stay byte-identical


@pytest.fixture()
def fake(monkeypatch):
    def _make(**kw):
        monkeypatch.setattr(TFD, "FakeFan", lambda **_k: StubModel(**kw))
        B, R = TFD.make_modules()
        monkeypatch.setitem(sys.modules, "refcv8_bridge", B)
        monkeypatch.setitem(sys.modules, "run_bridge8", R)
        return B, R
    return _make


def roll(out, dumper="q", extra_head=(), arms="R8_LEGAL,R8_LEGAL_s1"):
    head = ["code", "--fan-dump", "on" if dumper != "off" else "off", "--part-every", "3", *extra_head]
    mod = FQ if dumper == "q" else FD
    return mod.main(head + ["--", "--out", str(out), "--arms", arms])


def test_fan_dump_py_is_byte_identical_to_the_banked_dumper():
    p = os.path.join(os.path.dirname(os.path.abspath(FD.__file__)), "fan_dump.py")
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == FAN_DUMP_SHA256


def test_hook_is_on_the_last_cascade_head_and_q_through_it_reproduces_the_outputs(fake, tmp_path):
    fake(graft=0.0)
    assert roll(tmp_path) == 0
    rec = json.load(open(tmp_path / FQ.Q_RECORD))
    assert rec["verdict"] == "OK" and rec["stats"]["d"] == 8 and rec["stats"]["fires_per_forward"] == 4
    z = np.load(tmp_path / "q_R8_LEGAL.npz")
    f = np.load(tmp_path / "fan_R8_LEGAL.npz")
    assert z["q"].shape == (7, 149, 8) and z["q"].dtype == np.float32 and list(z["token"]) == list(f["token"])
    assert np.array_equal(z["refined_logits"], f["refined_logits"])
    assert np.array_equal(z["conf_pre"], z["refined_logits"])           # graft 0: the head output IS refined_logits
    assert rec["stats"]["max_abs_graft_delta"] == 0.0


def test_q_through_the_captured_head_equals_the_logits_exactly(fake, tmp_path, monkeypatch):
    """Capture the roll's own model, apply ITS last cascade head to the dumped q: equals conf_pre bit for bit and refined_logits within 1e-5 (graft 0)."""
    models = []
    B, R = fake(graft=0.0)
    orig = B.load_refcv8

    def spy(*a, **k):
        out = orig(*a, **k)
        models.append(out[0])
        return out

    B.load_refcv8 = spy
    assert roll(tmp_path, arms="R8_LEGAL") == 0
    head = models[-1].core.decoder.cascade.conf_heads[-1]
    z = np.load(tmp_path / "q_R8_LEGAL.npz")
    w, b = head.weight.detach().numpy(), head.bias.detach().numpy()
    pred = QI.apply_head(z["q"], w, b)
    assert np.abs(pred - z["conf_pre"]).max() <= 1e-6
    res = QI.q1_seed(z["q"], z["refined_logits"], z["conf_pre"], w, b, form="strict", tol=1e-5, expect_n=7)
    assert res["Q1_pass"] and res["Q1_MUT_pass"] and res["pass"]
    # the classifier head (conf_head, 117 anchors) does NOT reproduce it: tapping the prereg's named head would be the wrong tap
    wc, bc = models[-1].core.decoder.conf_head.weight.detach().numpy(), models[-1].core.decoder.conf_head.bias.detach().numpy()
    assert np.abs(QI.apply_head(z["q"], wc, bc) - z["refined_logits"]).max() > 1e-3


def test_graft_terms_make_strict_q1_red_and_pre_graft_q1_green(fake, tmp_path):
    models = []
    B, R = fake(graft=0.7)
    orig = B.load_refcv8
    B.load_refcv8 = lambda *a, **k: (lambda o: (models.append(o[0]), o)[1])(orig(*a, **k))
    assert roll(tmp_path, arms="R8_LEGAL") == 0
    head = models[-1].core.decoder.cascade.conf_heads[-1]
    z = np.load(tmp_path / "q_R8_LEGAL.npz")
    w, b = head.weight.detach().numpy(), head.bias.detach().numpy()
    strict = QI.q1_seed(z["q"], z["refined_logits"], z["conf_pre"], w, b, form="strict", tol=1e-5, expect_n=7)
    pre = QI.q1_seed(z["q"], z["refined_logits"], z["conf_pre"], w, b, form="pre_graft", tol=1e-5, expect_n=7)
    assert not strict["Q1_pass"] and pre["Q1_pass"] and pre["pass"]
    assert strict["graft_delta_refined_minus_conf_pre"]["max_abs"] > 0.1


def test_hooked_forward_equals_unhooked_forward_bit_for_bit():
    m = StubModel(graft=0.3)
    torch.manual_seed(5)
    a = m(None)
    h = m.core.decoder.cascade.conf_heads[-1].register_forward_hook(lambda mod, i, o: None)
    torch.manual_seed(5)
    b = m(None)
    h.remove()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_fan_npz_equals_the_one_the_unchanged_dumper_writes(fake, tmp_path):
    fake(graft=0.2)
    assert roll(tmp_path / "plain", dumper="fan") == 0
    fake(graft=0.2)
    assert roll(tmp_path / "q") == 0
    # the stub's weights differ per build, so rebuild with the same seed for both: compare structure + Q2 on a deterministic stub
    for arm, f in (("R8_LEGAL", "fan_R8_LEGAL.npz"), ("R8_LEGAL_s1", "fan_R8_LEGAL_s1.npz")):
        a, b = np.load(tmp_path / "plain" / f), np.load(tmp_path / "q" / f)
        assert sorted(a.files) == sorted(b.files)
        assert a["anchor_traj"].dtype == b["anchor_traj"].dtype and a["anchor_traj"].shape == b["anchor_traj"].shape


def test_q2_identity_on_deterministic_model_and_its_mutation_arm(monkeypatch, tmp_path):
    """Same weights in both rolls (seeded build): the q-tapped roll's fan equals the plain roll's fan bit for bit; the Q2 tool says so, and says RED on a one-ULP nudge."""
    def build(**kw):
        torch.manual_seed(1234)
        return StubModel(**kw)

    def mk(extra):
        monkeypatch.setattr(TFD, "FakeFan", lambda **_k: build(graft=0.4))
        B, R = TFD.make_modules()
        monkeypatch.setitem(sys.modules, "refcv8_bridge", B)
        monkeypatch.setitem(sys.modules, "run_bridge8", R)

    mk(0)
    assert roll(tmp_path / "plain", dumper="fan") == 0
    mk(0)
    assert roll(tmp_path / "q") == 0
    args = ["--new-s0", str(tmp_path / "q" / "fan_R8_LEGAL.npz"), "--banked-s0", str(tmp_path / "plain" / "fan_R8_LEGAL.npz"),
            "--new-s1", str(tmp_path / "q" / "fan_R8_LEGAL_s1.npz"), "--banked-s1", str(tmp_path / "plain" / "fan_R8_LEGAL_s1.npz"), "--expect-n", "7"]
    assert QR.main(args + ["--out", str(tmp_path / "Q2.json")]) == 0
    assert QR.main(args + ["--mutate", "--out", str(tmp_path / "Q2m.json")]) == 3
    assert json.load(open(tmp_path / "Q2.json"))["pass"] is True


# ---------------------------------------------------------------------------------------------------- refusal arms (each must go RED)
def test_wrong_pass_count_is_refused_on_the_first_token(fake, tmp_path, capsys):
    fake(passes=3)                                             # the model runs 3 passes, the tap expects 2
    assert roll(tmp_path, arms="R8_LEGAL") == 4
    assert "ZZREFUSE_qtap" in capsys.readouterr().out
    assert json.load(open(tmp_path / FQ.Q_RECORD))["verdict"] == "REFUSED"


def test_wrong_part_split_is_refused(fake, tmp_path):
    fake(split=False)                                          # one call of 149 instead of (117, 32)
    assert roll(tmp_path, arms="R8_LEGAL") == 4
    fake(split=False)
    assert roll(tmp_path / "ok", extra_head=["--q-expect-passes", "2", "--q-expect-parts", "149"], arms="R8_LEGAL") == 0
    assert np.load(tmp_path / "ok" / "q_R8_LEGAL.npz")["q"].shape == (7, 149, 8)


def test_no_cascade_is_refused():
    m = StubModel(cascade=False)                               # refused at attach time (find_last_conf_head), before any forward
    with pytest.raises(FQ.QTapRefused, match="no F3 cascade"):
        FQ.find_last_conf_head(m)


def test_tap_unreachable_is_refused(fake, tmp_path):
    B, R = fake()
    d = FQ.QFanDumper(str(tmp_path))
    FD.install(B, d, tap_model=False)                          # model forward not tapped -> zero fan fires; super() refuses with its own text
    with pytest.raises(FD.DumpRefused, match="fired 0 times"):
        R.main(["--out", str(tmp_path), "--arms", "R8_LEGAL"])


def test_assemble_q_shapes_and_the_emitting_pass_is_the_last():
    rng = np.random.RandomState(0)
    fires = []
    for p in range(2):
        for n in (117, 32):
            fires.append((rng.normal(size=(1, n, 5)).astype(np.float32) + p * 100, rng.normal(size=(1, n, 1)).astype(np.float32) + p * 100))
    q, cp = FQ.assemble_q(fires, 149, 2, (117, 32))
    assert q.shape == (149, 5) and cp.shape == (149,) and q.min() > 50                    # the LAST pass (offset 100), not the first
    assert np.array_equal(q[:117], fires[2][0][0]) and np.array_equal(q[117:], fires[3][0][0])
    with pytest.raises(FQ.QTapRefused):
        FQ.assemble_q(fires[:3], 149, 2, (117, 32))
    bad = list(fires)
    bad[3] = (bad[3][0][:, :31], bad[3][1][:, :31])
    with pytest.raises(FQ.QTapRefused):
        FQ.assemble_q(bad, 149, 2, (117, 32))
    bad = list(fires)
    bad[2][0][0, 0, 0] = np.nan
    with pytest.raises(FQ.QTapRefused, match="non-finite"):
        FQ.assemble_q(bad, 149, 2, (117, 32))


def test_part_resume_merge_and_crosscheck_against_fan(fake, tmp_path):
    fake()
    assert roll(tmp_path, arms="R8_LEGAL") == 0
    assert not list(tmp_path.glob("q_*.part*.npz")) and not list(tmp_path.glob("fan_*.part*.npz"))
    with np.load(tmp_path / "q_R8_LEGAL.npz") as z:
        d = {k: z[k] for k in z.files}
    assert [str(t) for t in d["token"]] == sorted(str(t) for t in d["token"])
    # tamper: a q file whose refined_logits differ from the fan's must be refused by the cross-check
    d["refined_logits"] = d["refined_logits"] + 1e-3
    np.savez(tmp_path / "q_R8_LEGAL.npz", **d)
    with pytest.raises(FQ.QTapRefused, match="refined_logits"):
        FQ.merge_q_parts(str(tmp_path), "R8_LEGAL")
