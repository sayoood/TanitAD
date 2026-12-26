"""R10-SCR: the box-overfit harness replay builds the per-term PDM scorer HEADS the argv declares, as train() and the eval loader do.

WHY (MEASURED on Thor 2026-12-07 22:10Z, bind of nt-r10scr-s0 at 4e09d62d): the harness refused at its build check --
``--online-pdm-scorer: declared True but BUILT False (read from core.decoder.r10_scr is not None)``, ``--r10-scorer-hidden ... AttributeError: 'AnchoredDiffusionDecoder'
object has no attribute 'r10_scr'``, ``--w-r10-scorer: declared 1.0 but BUILT 0.0``, ``--r10-label-backend`` / ``--r10-label-workers`` BUILT None. train() attaches the heads with
``_r10s.attach(model, args)`` before its G-DVB (refc_v3_train.py:11419); the eval loader does it at refcv7_loader.py:543-548 and flags the build ``_r10_eval_build``.

* (a) the harness replay of a tiny refcv8 + R10-SCR rig (the real nt-r10scr-s0 R10 tokens) builds ``core.decoder.r10_scr``, is G-DVB clean, flags the build and
  stamps the record (heads built, labeller NOT built, with a reason);
* (b) MUTATION: with ``tr._r10s.attach`` a no-op the build REFUSES with "NOT the declared launch model" and the MEASURED mismatch rows;
* (c) CONTROL: without ``--online-pdm-scorer`` nothing is built, flagged or stamped;
* (d) RNG neutrality: the global torch RNG state after the build equals that of the same build without the attach.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import torch

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG                                           # noqa: E402
import test_g_box_overfit_near_lift as NL                          # noqa: E402  (tiny K0 rig + harness helpers)

GBO_PATH = STACK / "scripts" / "g_box_overfit.py"
TRAINER_PATH = STACK / "scripts" / "refc_v3_train.py"
RUNS = STACK / "ops" / "runs.d"
#: the R10-SCR tokens of the REAL launch argv that the harness build reads (placeholders / host paths are not among them)
R10_TOKENS = ["--online-pdm-scorer", "--w-r10-scorer", "1.0", "--r10-scorer-hidden", "256", "--r10-label-backend", "pdm", "--r10-label-workers", "8"]
#: the real argv's refcv8 block, minus the flags that need host data (v9 labels, v2 caches)
REFCV8 = ["--refcv8", "--w-r8-cons", "0.05", "--r8-n-alloc", "32", "--r8-alloc-emit", "--r8-alloc-emit-start", "1000", "--w-r8-alloc-l1", "1.0",
          "--w-r8-listwise", "0.0", "--w-r8-sat", "0.1", "--w-r8-subscore", "0.5", "--r8-lat-prior-dropout", "0.3", "--r8-no-rc", "--r8-speed-input", "label",
          "--join-defect-masks", str(STACK / "tanitad" / "configs" / "refcv8_join_label_defects_train4572.json")]


def _real_r10_tokens() -> list:
    a = list(json.loads((RUNS / "nt-r10scr-s0.argv.json").read_text(encoding="utf-8"))["argv"])
    i = a.index("--online-pdm-scorer")
    return [str(x) for x in a[i:i + 9]]


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    d = tmp_path_factory.mktemp("gbo_r10scr_build")
    NL._synth_inputs(d)
    base = NL._argv(d) + REFCV8
    T = NL._load("refc_v3_train_r10scr_gbo_ref", TRAINER_PATH)
    G = NL._load("g_box_overfit_r10scr_build_t", GBO_PATH)
    return types.SimpleNamespace(d=d, T=T, G=G, base=base, on=base + R10_TOKENS)


def test_the_tokens_used_here_are_the_real_launch_argvs():
    assert _real_r10_tokens() == R10_TOKENS


def test_the_harness_replay_builds_the_R10_SCR_heads_and_stamps_the_record(rig):
    m, ad = NL._harness_model(rig.G, rig.T, rig.on)
    assert ad.dvb_mismatches == []                                                      # G-DVB clean
    dec = m.core.decoder
    assert dec.r10_scr is not None and dec.r10_cfg.enabled and int(dec.r10_scr.hidden) == 256
    assert m._r10_eval_build is True and getattr(m, "_r10_labeller", None) is None     # heads yes, labeller no
    st = ad.r10_scorer_stamp
    assert st["built"] is True and st["n_params"] > 0 and st["labeller_built"] is False
    assert st["labeller_not_built_why"].strip() and st["declared"]["enabled"] is True


def test_RED_without_the_attach_the_harness_refuses_with_the_MEASURED_rows(rig, monkeypatch):
    G = NL._load("g_box_overfit_r10scr_red_t", GBO_PATH)
    T = NL._load("refc_v3_train_r10scr_red_ref", TRAINER_PATH)
    monkeypatch.setattr(T._r10s, "attach", lambda model, args, **kw: T._r10s.config_from_args(args))   # the pre-fix replay: cfg only, no heads
    with pytest.raises(SystemExit) as e:
        NL._harness_model(G, T, rig.on)
    msg = str(e.value)
    assert msg.startswith("[gbo] the replayed build is NOT the declared launch model:")
    assert "--online-pdm-scorer: declared True but BUILT False (read from core.decoder.r10_scr is not None)" in msg
    monkeypatch.undo()                                                                  # control: the real attach builds it clean
    assert NL._harness_model(G, T, rig.on)[1].dvb_mismatches == []


def test_CONTROL_without_the_switch_nothing_is_built_flagged_or_stamped(rig):
    m, ad = NL._harness_model(rig.G, rig.T, rig.base)
    assert ad.dvb_mismatches == []
    assert getattr(m.core.decoder, "r10_scr", None) is None
    assert not hasattr(m, "_r10_eval_build") and ad.r10_scorer_stamp is None


def test_the_attach_is_RNG_neutral_and_moves_no_other_init(rig, monkeypatch):
    m_on, _ = NL._harness_model(rig.G, rig.T, rig.on)
    rng_on = torch.get_rng_state().clone()
    T2 = NL._load("refc_v3_train_r10scr_rng_ref", TRAINER_PATH)
    G2 = NL._load("g_box_overfit_r10scr_rng_t", GBO_PATH)
    off_argv = rig.base                                                                 # same build, the R10 switch off (attach builds nothing)
    m_off, _ = NL._harness_model(G2, T2, off_argv)
    rng_off = torch.get_rng_state().clone()
    assert torch.equal(rng_on, rng_off)                                                 # the dedicated init stream restores the global state
    d_on, d_off = LG.state_digests(m_on.state_dict()), LG.state_digests(m_off.state_dict())
    extra = sorted(set(d_on) - set(d_off))
    assert extra and all(k.startswith("core.decoder.r10_scr.") for k in extra) and sorted(set(d_off) - set(d_on)) == []
    assert [k for k in d_off if d_on[k] != d_off[k]] == []                              # every pre-existing parameter is bit-identical


def test_the_gate_judge_accepts_a_record_carrying_the_r10_scorer_field_and_pins_no_harness_hash(rig):
    """launch_gate: `box_r10_stamp_reasons` reads only `r10_heads_not_certified[_why]` (the TRAINING-ONLY R10 heads) -- an extra `r10_scorer` key is inert, and
    the harness identity (`identity_block`) hashes the build argv and the harness inputs, never this file's bytes: no pin to move."""
    m, ad = NL._harness_model(rig.G, rig.T, rig.on)
    rec = {"r10_scorer": ad.r10_scorer_stamp}
    reasons, det = LG.box_r10_stamp_reasons("t", rec, rig.on)
    assert reasons == [] and det["argv_r10_set"] == []
    h = {"other_args": {}, "audit_inputs": {}, "roots": {}}
    assert rig.G.identity_block(rig.on, h)["effective_build_argv_exact"] == rig.G.harness_build_argv(rig.on)[0]
