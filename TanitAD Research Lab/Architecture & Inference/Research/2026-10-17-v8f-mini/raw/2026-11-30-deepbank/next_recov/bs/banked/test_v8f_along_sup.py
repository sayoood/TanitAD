"""PREREG_L2_BS (B-s): ``--w-along-sup`` / ``--along-sup-windows`` in ``stack/scripts/v8f_mini_train.py`` -- the along head (``--along-head on``) gets its OWN supervised loss toward the recovery speed.

dv_tgt = the LOGGED speed at NOW minus the window's OWN speed at NOW (m/s) = ``-dv`` of the read (``pre_offsets``: own_v - logged_v). Reachability, hop by hop (each hop with a control that reads exactly 0.0):

  argv -> make_along_sup -> the stage -> declared_vs_built (bad_along_sup) -> the loop: logged kin3[:, 0] BEFORE the stages, labels from the post-stage kin3 -> AlongSup.add (hook on along_head) -> total -> backward

  (a) w 0.0 gives the L2B total loss bit-for-bit (the L2B tree's own trainer, same argv, same bank)
  (b) w > 0: every ``along_head.*`` parameter gets a non-zero gradient from the new term alone; an unreachable parameter reads exactly 0.0
  (c) dv_tgt equals a hand-computed value, on a synthetic window (both window kinds) and on a real DAgger swap of the bank
  (d) w > 0 without the head (or without a swap) is REFUSED, by the gate function and by the real trainer
  (e) end to end through ``main``: the term is in the log, the levers carry both flags, the head left its zero init
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "stack", REPO / "taniteval", REPO / "stack" / "scripts", REPO / "stack" / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from tanitad.data import v8f_dagger as DG  # noqa: E402
from tanitad.data import v8f_mini_data as D  # noqa: E402
from tanitad.models import v8f_mini as M  # noqa: E402
import v8f_mini_train as TR  # noqa: E402
import test_v8f_dagger_train as DT  # noqa: E402  (the DAgger fixtures: a trainer-written checkpoint, a bank, the synthetic world)

pack = DT.pack                                                    # the module fixture, re-exported (pytest resolves fixtures by name in THIS module)
torch.set_num_threads(1)
L2B_TRAIN = Path(os.environ.get("L2B_TRAIN", "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b/stack/scripts/v8f_mini_train.py"))
L2B_TANITEVAL = os.environ.get("L2B_TANITEVAL", "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b/taniteval")
OWN_TRAIN = REPO / "stack" / "scripts" / "v8f_mini_train.py"
HEAD_KEYS = ("along_head.0.weight", "along_head.0.bias", "along_head.2.weight", "along_head.2.bias")


def _wake_head(model, seed=21):
    """The along head's last layer is zero-init (a zero last weight blocks the gradient of every layer under it): wake it, as training does."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p_ in model.along_head.parameters():
            p_.copy_(torch.randn(p_.shape, generator=g) * 0.3)
    return model


def _model_with_head(pk, wm="b"):
    J = pk.J
    cfg = M.V8FMiniConfig(**{**DT.TINY, "hmax": 16, "wm": wm, "along_head": "on"})
    mu, sd = M.cons_stats(J)
    return DT._woken(_wake_head(M.V8FMini(cfg, M.P10Prior.synthetic(0), mu, sd))), cfg


# ------------------------------------------------------------------------------------------------ flags
def test_flags_exist_default_off_and_have_a_gate_entry():
    a = TR.build_parser().parse_args(["--out", "x"])
    assert a.w_along_sup == 0.0 and a.along_sup_windows == "swap" and TR.ALONG_SUP_WINDOWS == ("swap", "all")
    dests = {act.dest for act in TR.build_parser()._actions if act.dest != "help"}
    assert dests == set(TR.FLAG_CHECKS) and {"w_along_sup", "along_sup_windows"} <= dests
    assert TR.FLAG_CHECKS["w_along_sup"] == "alongsup:w_along_sup" and TR.FLAG_CHECKS["along_sup_windows"] == "alongsup:along_sup_windows"
    assert {"w_along_sup", "along_sup_windows"} <= set(TR.WM_ONLY_DEFAULT_DESTS)
    assert TR.make_along_sup(a) is None, "w 0 builds no stage"


# ------------------------------------------------------------------------------------------------ (c) the label, hand-computed
def test_c_label_on_a_synthetic_window_both_window_kinds():
    v_log = torch.tensor([5.0, 7.0, 3.0, float("nan")])                    # the LOGGED speed at NOW
    post = {"kin3": torch.tensor([[4.0, 0, 0], [7.0, 0, 0], [6.0, 0, 0], [2.0, 0, 0]])}    # the speed the loss receives: own on a swapped row, logged elsewhere
    sel = torch.tensor([True, False, True, True])
    y, ok = TR.along_sup_labels(v_log, post, "swap", sel)
    assert y.tolist() == [1.0, 0.0, -3.0, 0.0] and ok.tolist() == [True, False, True, False]     # row 0: logged 5 - own 4 = +1 (the own state is slower: speed up); row 2: 3 - 6 = -3; row 3: NaN label -> ok False, y 0.0
    y2, ok2 = TR.along_sup_labels(v_log, post, "all", None)
    assert y2.tolist() == [1.0, 0.0, -3.0, 0.0] and ok2.tolist() == [True, True, True, False]      # an unswapped row carries the label 0.0
    assert torch.isfinite(y).all() and torch.isfinite(y2).all()
    with pytest.raises(ValueError):
        TR.along_sup_labels(v_log, post, "swap", None)                      # swap windows with no selection mask: refused, not approximated
    with pytest.raises(ValueError):
        TR.along_sup_labels(v_log, post, "other", sel)


def test_c_label_on_a_real_swap_equals_the_banks_own_speed_minus_the_logged_one(pack):
    model, b, cfg, dag = DT.probe_parts(pack, p=1.0, n=24)
    v_log = b["kin3"][:, 0].float().clone()
    b2 = dag.apply(b, 0)
    sel = dag.last["sel"]
    assert int(sel.sum()) > 1
    idx = dag.last["record_idx"]
    own_v = torch.from_numpy(np.asarray(dag.bank.gather(idx)["kin3"])[:, 0]).float()            # hand route: the bank record's own v0 (kin3[:, 0])
    y, ok = TR.along_sup_labels(v_log, b2, "swap", sel)
    rows = sel.nonzero(as_tuple=True)[0]
    assert torch.equal(ok, sel & torch.isfinite(y)) and int(ok.sum()) == int(sel.sum())
    assert torch.allclose(y[rows], v_log[rows] - own_v, atol=1e-6)
    assert float((own_v - v_log[rows]).abs().max()) > 0.0, "the fixture swap must move the speed or this test proves nothing"
    ya, oka = TR.along_sup_labels(v_log, b2, "all", sel)
    assert torch.equal(ya[~sel], torch.zeros(int((~sel).sum()))) and bool(oka[~sel].all()), "an unswapped row: label exactly 0.0, still in the mask under 'all'"
    assert torch.equal(ya[rows], y[rows])


def test_c_the_label_never_enters_a_model_input(pack):
    """dv_tgt is built from kin3 (a model INPUT, read as before) and is attached to nothing the model reads: the loss reads batch keys by name, and ``along_sup_*`` are not among them; the stage holds
    the labels as loop locals and ``AlongSup.add`` takes them as arguments after ``model.loss`` has run."""
    import inspect
    src = inspect.getsource(M)
    assert "along_sup" not in src and "dv_tgt" not in src, "the model file never sees the label"
    model, b, cfg, dag = DT.probe_parts(pack, p=1.0, n=24)
    model2, _ = _model_with_head(pack)
    model2.eval()
    g = lambda: torch.Generator().manual_seed(7)                            # noqa: E731
    torch.manual_seed(3)                                                      # the loss draws from the global stream too
    base = model2.loss(dict(b), p_gt=0.5, gen=g())["terms"]["total"]
    y = torch.full((24,), 3.0)
    torch.manual_seed(3)
    again = model2.loss({**b, "along_sup_y": y, "along_sup_ok": torch.ones(24, dtype=torch.bool)}, p_gt=0.5, gen=g())["terms"]["total"]
    assert float(base) == float(again), "an extra batch key changes nothing the model computes"


# ------------------------------------------------------------------------------------------------ (b) gradient from the new term alone
def test_b_every_along_head_parameter_gets_a_nonzero_gradient_from_the_new_term_alone(pack):
    model, cfg = _model_with_head(pack)
    _, b, _, dag = DT.probe_parts(pack, p=1.0, n=24)
    v_log = b["kin3"][:, 0].float().clone()
    b2 = dag.apply(b, 0)
    y, ok = TR.along_sup_labels(v_log, b2, "swap", dag.last["sel"])
    st = TR.AlongSup(1.0, "swap").attach(model)
    model.zero_grad(set_to_none=True)
    st.clear()
    out = model.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(7))
    assert len(st.cap) == 1, "the along head runs exactly once in the loss"
    term = TR.along_sup_term(st.cap[0], y, ok)
    assert float(term) > 0.0
    term.backward()                                                          # the new term ALONE (the plan loss was computed but never backpropagated)
    named = dict(model.named_parameters())
    for k in HEAD_KEYS:
        g = named[k].grad
        assert g is not None and float(g.abs().sum()) > 0.0, f"{k}: no gradient from the new term"
    for k in ("head_o.2.weight", "head_o.2.bias"):                           # O's residual head consumes h but does not produce dv_hat: the term cannot reach it
        g = named[k].grad
        assert g is None or float(g.abs().sum()) == 0.0, f"{k} must read exactly 0.0"
    assert all(p_.grad is None or float(p_.grad.abs().sum()) == 0.0 for n_, p_ in named.items() if n_.startswith("prior.")), "the frozen prior reads exactly 0.0"
    # control: an all-false mask gives exactly 0.0 term and exactly 0.0 head gradient
    model.zero_grad(set_to_none=True)
    st.clear()
    model.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(7))
    t0 = TR.along_sup_term(st.cap[0], y, torch.zeros_like(ok))
    assert float(t0) == 0.0
    t0.backward()
    assert all(named[k].grad is None or float(named[k].grad.abs().sum()) == 0.0 for k in HEAD_KEYS)
    st.detach()
    assert not model.along_head._forward_hooks


def test_b_add_puts_w_times_the_term_into_the_total_and_nothing_else(pack):
    model, cfg = _model_with_head(pack)
    _, b, _, dag = DT.probe_parts(pack, p=1.0, n=24)
    v_log = b["kin3"][:, 0].float().clone()
    b2 = dag.apply(b, 0)
    y, ok = TR.along_sup_labels(v_log, b2, "swap", dag.last["sel"])
    st = TR.AlongSup(0.25, "swap").attach(model)
    st.clear()
    T = model.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(7))["terms"]
    T2 = st.add(T, y, ok)
    assert set(T2) == set(T) | {"along_sup"} and T2["total"] is not T["total"] and set(T) <= set(T2)
    assert float(T2["total"] - T["total"] - 0.25 * T2["along_sup"]) == pytest.approx(0.0, abs=1e-4) and float(T2["along_sup"]) > 0.0
    assert all(T2[k] is T[k] for k in T if k != "total"), "every other term is the model's own"
    with pytest.raises(RuntimeError, match="ZZALONGSUP-NOT-REACHEDZZ"):
        st.add(T, y, ok)                                                      # the capture was consumed: a second add without a loss is refused
    st.detach()


# ------------------------------------------------------------------------------------------------ (d) refusals
def _gate_args(extra):
    return TR.build_parser().parse_args(["--out", "x", "--d", "32", "--n-q", "2", *extra])


class _Dag:
    active, p, mode = True, 0.5, "swap"


def _built(extra, with_head, dag):
    a = _gate_args(extra)

    class Mdl:
        along_head = object() if with_head else None
    return a, Mdl(), dag


def test_d_gate_refusals():
    ok_args = ["--along-head", "on", "--w-along-sup", "0.5"]
    a, m, _ = _built(ok_args, True, _Dag())
    assert TR.bad_along_sup(a, TR.make_along_sup(a), m, _Dag()) == []
    a, m, _ = _built(["--w-along-sup", "0.5"], False, _Dag())                                  # w > 0 without --along-head on
    bad = TR.bad_along_sup(a, TR.make_along_sup(a), m, _Dag())
    assert any("needs --along-head on" in x for x in bad)
    a, m, _ = _built(ok_args, True, None)                                                       # w > 0 without a swap
    assert any("needs --dagger-p > 0" in x for x in TR.bad_along_sup(a, TR.make_along_sup(a), m, None))
    class AddDag(_Dag):
        mode = "add"
    assert any("--dagger-mode swap" in x for x in TR.bad_along_sup(a, TR.make_along_sup(a), m, AddDag()))
    a, m, _ = _built(["--along-sup-windows", "all"], True, _Dag())                              # a window kind beside w 0
    assert any("declared and does nothing" in x for x in TR.bad_along_sup(a, None, m, _Dag()))
    a, m, _ = _built(["--w-along-sup", "-1", "--along-head", "on"], True, _Dag())
    assert any("finite number >= 0" in x for x in TR.bad_along_sup(a, None, m, _Dag()))
    a, m, _ = _built(ok_args, True, _Dag())
    assert any("but built" in x for x in TR.bad_along_sup(a, TR.AlongSup(0.7, "swap"), m, _Dag()))     # a stage that is not the declared one
    assert any("no stage was built" in x for x in TR.bad_along_sup(a, None, m, _Dag()))
    assert any("LoRA" in x for x in TR.bad_along_sup(a, TR.make_along_sup(a), m, _Dag(), enc=object()))


def test_d_the_real_trainer_refuses_w_without_the_head(tmp_path):
    with pytest.raises(SystemExit, match="ZZDVB-REFUSEDZZ"):
        TR.main(["--out", str(tmp_path / "r1"), *DT.COMMON, "--steps", "1", "--w-along-sup", "0.5"])
    with pytest.raises(SystemExit, match="ZZDVB-REFUSEDZZ"):                                    # head on, no swap
        TR.main(["--out", str(tmp_path / "r2"), *DT.COMMON, "--steps", "1", "--along-head", "on", "--w-along-sup", "0.5"])


# ------------------------------------------------------------------------------------------------ (a) + (e) through main
def _run_trainer(script, out, extra, env_extra=None):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": os.pathsep.join([str(Path(script).parents[1]), L2B_TANITEVAL, str(Path(script).parent)])}
    code = "\n".join([
        "import json,sys",
        "from tanitad.data import v8f_mini_data as D",
        "orig = D.make_synthetic_world",
        "D.make_synthetic_world = lambda root, n_train=6, n_eval=3, T=70, seed=0, **kw: orig(root, n_train=n_train, n_eval=n_eval, T=%d, seed=seed, **kw)" % DT.SYN_T,   # the fixture's world is T = 90 (the bank's window list is keyed to it)
        "import v8f_mini_train as TR",
        "sys.exit(TR.main(json.loads(sys.argv[1])))",
    ])
    r = subprocess.run([sys.executable, "-c", code, json.dumps(["--out", str(out), *DT.COMMON, *extra])], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(out.parent))
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return [json.loads(x) for x in (out / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.skipif(not L2B_TRAIN.exists(), reason="the L2B tree's trainer is not on this machine")
def test_a_w_zero_is_the_l2b_loss_bit_for_bit(pack, tmp_path):
    common = ["--steps", "3", *DT.DAG(pack, p=0.5), "--along-head", "on", "--dagger-label", "human"]
    log_l2b = _run_trainer(L2B_TRAIN, tmp_path / "l2b", common)
    log_bs = _run_trainer(OWN_TRAIN, tmp_path / "bs", [*common, "--w-along-sup", "0.0", "--along-sup-windows", "swap"])
    strip = lambda L: [{k: v for k, v in r.items() if k != "sec"} for r in L]                    # noqa: E731
    assert len(log_l2b) == len(log_bs) == 3
    assert strip(log_l2b) == strip(log_bs), "w 0.0: every logged number (the total included) and the key set are the L2B run's, bit for bit"
    assert not any("along_sup" in k for r in log_bs for k in r)
    s_l2b, s_bs = (json.loads((tmp_path / n / "summary.json").read_text(encoding="utf-8")) for n in ("l2b", "bs"))
    assert s_l2b["levers"].keys() == s_bs["levers"].keys() and "along_sup" not in s_bs["levers"]


def test_e_end_to_end_the_term_is_logged_the_levers_carry_both_flags_and_the_head_leaves_its_zero_init(pack, tmp_path):
    out = tmp_path / "on"
    assert TR.main(["--out", str(out), *DT.COMMON, "--steps", "4", *DT.DAG(pack, p=0.5), "--along-head", "on", "--w-along-sup", "0.5", "--along-sup-windows", "swap", "--lr", "1e-3"]) == 0
    log = DT._log(out)
    assert all("along_sup" in r and math.isfinite(r["along_sup"]) and "along_sup_n" in r for r in log)
    assert sum(r["along_sup_n"] for r in log) > 0 and max(r["along_sup"] for r in log) > 0.0
    for fname in ("summary.json", "selfcheck.json"):
        lv = json.loads((out / fname).read_text(encoding="utf-8"))["levers"]
        assert lv["along_sup"] == {"w_along_sup": 0.5, "along_sup_windows": "swap"}, fname
    ck = torch.load(out / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert float(ck["model"]["along_head.2.weight"].abs().sum()) > 0.0
    off = tmp_path / "all"                                                                        # the other window kind runs end to end too
    assert TR.main(["--out", str(off), *DT.COMMON, "--steps", "2", *DT.DAG(pack, p=0.5), "--along-head", "on", "--w-along-sup", "0.5", "--along-sup-windows", "all"]) == 0
    assert all(r["along_sup_n"] == 16 for r in DT._log(off)), "all windows: every row of the batch carries the term"


def test_e_the_loop_takes_the_logged_speed_before_the_stages(pack, tmp_path, monkeypatch):
    """A spy on the label call the loop makes: on an UNSWAPPED row the speed the loop captured before the stages equals the post-stage kin3 speed exactly; on a swapped row it differs from it (the own state
    moved the speed) and the label is the difference. Zeroing or dropping the capture (a mutation) turns this RED."""
    seen = []
    real = TR.along_sup_labels

    def spy(v_logged, b_post, windows, sel=None):
        y, ok = real(v_logged, b_post, windows, sel)
        seen.append((v_logged.clone(), b_post["kin3"][:, 0].float().clone(), None if sel is None else sel.clone(), y.clone(), ok.clone()))
        return y, ok
    monkeypatch.setattr(TR, "along_sup_labels", spy)
    out = tmp_path / "spy"
    assert TR.main(["--out", str(out), *DT.COMMON, "--steps", "3", *DT.DAG(pack, p=0.5), "--along-head", "on", "--w-along-sup", "0.5"]) == 0
    assert len(seen) == 3
    n_sw = 0
    for v_log, v_post, sel, y, ok in seen:
        assert torch.equal(v_log[~sel], v_post[~sel]), "an unswapped row: the logged speed captured before the stages is the batch's own"
        assert torch.equal(y[sel], (v_log - v_post)[sel]) and torch.equal(ok, sel & torch.isfinite(y))
        n_sw += int(sel.sum())
        if int(sel.sum()):
            assert float((v_log[sel] - v_post[sel]).abs().max()) > 0.0
    assert n_sw > 0
