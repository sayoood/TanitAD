"""R10-SCR: the heads + the labeller are attached BEFORE the launch gate's capture point (`trainer_capture(T, "model")`).

WHY (MEASURED, Thor gate at b2f076ce, 2026-12-08): `launch_gate.py run --profile r10scr` refused. G-DVB: `--online-pdm-scorer: declared True but BUILT False`,
`--r10-scorer-hidden: AttributeError ... no attribute 'r10_scr'`, `--w-r10-scorer: declared 1.0 but BUILT 0.0`, `--r10-label-backend` / `--r10-label-workers` BUILT None;
G-EVAL: strict load, `Missing key(s) ... core.decoder.r10_scr.mlp.*`. train() attached the heads / labeller after the DataLoader, the capture stops at the first
data-source call. Every earlier test built the model by hand, so nothing ran the trainer's real order.

* (a) GREEN: the captured model carries `core.decoder.r10_scr`, the labeller (backend pdm, workers 8, executor not started) and `_w_r10 == 1.0`; the five G-DVB rows read [];
* (b) MUTATION: `_r10s.attach` a no-op -> the rows report the mismatch; and the SOURCE-ORDER check (attach precedes the first `refuse_eval_clips_in_train(` call in
  train()) flips RED on a text copy with the call moved after;
* (c) CONTROL: without `--online-pdm-scorer` nothing is built and no `_r10_labeller` / `_w_r10` exists;
* (d) the captured model's state_dict loads STRICTLY into a second model built the way the eval loader builds it (RefCV3Model + `_r10s.attach`): G-EVAL's shape.
"""
from __future__ import annotations

import inspect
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
import test_g_box_overfit_near_lift as NL                          # noqa: E402
from test_g_box_overfit_r10scr_build import R10_TOKENS, REFCV8     # noqa: E402

TRAINER_PATH = STACK / "scripts" / "refc_v3_train.py"
ROWS = ("online_pdm_scorer", "r10_scorer_hidden", "w_r10_scorer", "r10_label_backend", "r10_label_workers")
#: `_pin_r10` demands the two data inputs by NAME only (never opened before the data source): sentinels
SENTINELS = ["--nt-token-table", "__unread__/nt_tokens.json", "--r10-metric-cache", "__unread__/metric_cache"]


def _rows(model, args) -> list:
    from tanitad.train import declared_vs_built as dvb
    out = []
    for r in ROWS:
        try:                                                                      # as `declared_vs_built.check`: a reader that cannot read is a mismatch
            out += [str(x) for x in dvb.REGISTRY[r].check(model, args) or []]
        except Exception as e:                                                    # noqa: BLE001
            out.append(f"--{r.replace('_', '-')}: {type(e).__name__}: {e}")
    return out


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    d = tmp_path_factory.mktemp("r10scr_gate_capture")
    NL._synth_inputs(d)
    base = NL._argv(d) + REFCV8
    on = base + R10_TOKENS + SENTINELS
    T = NL._load("refc_v3_train_r10scr_cap_ref", TRAINER_PATH)
    cap = LG.run_trainer_until(T, on, "model")
    return types.SimpleNamespace(d=d, T=T, base=base, on=on, cap=cap)


def test_GREEN_the_gate_capture_holds_the_heads_the_labeller_and_the_weight(rig):
    m, a = rig.cap["model"], rig.cap["args"]
    dec = m.core.decoder
    assert dec.r10_scr is not None and dec.r10_cfg.enabled and int(dec.r10_scr.hidden) == 256
    lab = m._r10_labeller
    assert lab.backend == "pdm" and lab.workers == 8 and lab._ex is None          # built, no process started
    assert m._w_r10 == 1.0
    assert not hasattr(m, "_r10_resolver")                                        # the resolver reads data: it stays after the data source
    assert _rows(m, a) == []                                                      # the five G-DVB rows are clean
    assert any(k.startswith("core.decoder.r10_scr.mlp.") for k in m.state_dict())


def test_MUTATION_without_the_attach_the_rows_report_the_gate_mismatch(rig, monkeypatch):
    T = NL._load("refc_v3_train_r10scr_cap_red", TRAINER_PATH)
    real_attach = T._r10s.attach                                                  # the module is shared: keep the real one for the eval-style twin
    monkeypatch.setattr(T._r10s, "attach", lambda model, args, **kw: T._r10s.config_from_args(args))
    cap = LG.run_trainer_until(T, rig.on, "model")
    bad = "\n".join(_rows(cap["model"], cap["args"]))
    assert "declared True but BUILT False" in bad and "no attribute 'r10_scr'" in bad
    assert len(_rows(cap["model"], cap["args"])) == 2                             # the heads' two rows; the labeller-side rows stay clean (`_r10_setup` ran)
    # the G-EVAL half of the same defect: the pre-fix capture lacks the head keys the eval-style build carries
    from tanitad.refs import refc_v3 as v3
    twin = v3.RefCV3Model(cap["model"].cfg)
    real_attach(twin, cap["args"])                                               # eval loader's build (refcv7_loader.py:543-548)
    res = twin.load_state_dict(cap["model"].state_dict(), strict=False)
    assert any(k.startswith("core.decoder.r10_scr.mlp.") for k in res.missing_keys)
    # the full pre-fix capture (heads AND labeller attached after the capture point): all five measured rows
    monkeypatch.setattr(T, "_r10_setup", lambda model, args, cfg: None)
    cap2 = LG.run_trainer_until(T, rig.on, "model")
    bad2 = _rows(cap2["model"], cap2["args"])
    assert len(bad2) == 5 and any("declared 1.0 but BUILT 0.0" in x for x in bad2)
    assert any("r10-label-backend" in x and "BUILT None" in x for x in bad2) and any("r10-label-workers" in x and "BUILT None" in x for x in bad2)
    monkeypatch.undo()


def _order(src: str) -> tuple[int, int]:
    body = src[src.index("def train("):]
    return body.index("_r10s.attach(model, args)"), body.index("refuse_eval_clips_in_train(")


def test_source_order_attach_precedes_the_first_data_source_call_and_flips_RED_when_moved():
    src = TRAINER_PATH.read_text(encoding="utf-8")
    a, r = _order(src)
    assert a < r
    # RED: a text copy with the attach line moved after the data-source block
    line = next(l for l in src.splitlines() if "_r10_cfg = _r10s.attach(model, args)" in l)
    moved = src.replace(line + "\n", "", 1)
    tail = "    withheld_stamp = _apply_withheld_bank(model, args, eps, device)\n"
    assert tail in moved
    moved = moved.replace(tail, tail + line + "\n", 1)
    a2, r2 = _order(moved)
    assert not a2 < r2


def test_CONTROL_without_the_switch_nothing_is_built(rig):
    cap = LG.run_trainer_until(NL._load("refc_v3_train_r10scr_cap_off", TRAINER_PATH), rig.base, "model")
    m = cap["model"]
    assert getattr(m.core.decoder, "r10_scr", None) is None
    assert not hasattr(m, "_r10_labeller") and not hasattr(m, "_w_r10")
    assert _rows(m, cap["args"]) == []
    assert not any(k.startswith("core.decoder.r10_scr.") for k in m.state_dict())


def test_the_captured_state_has_every_head_key_an_eval_loader_style_build_carries(rig):
    """G-EVAL's shape: eval loader = RefCV3Model(cfg) + `_r10s.attach` (refcv7_loader.py:543-548); loading the captured state must miss / add no `r10_scr` key
    (a bare twin lacks the modules train() attaches later, so only the head's own prefix is judged)."""
    from tanitad.refs import refc_v3 as v3
    m = rig.cap["model"]
    twin = v3.RefCV3Model(m.cfg)
    rig.T._r10s.attach(twin, rig.cap["args"])
    res = twin.load_state_dict(m.state_dict(), strict=False)
    pre = "core.decoder.r10_scr."
    assert [k for k in list(res.missing_keys) + list(res.unexpected_keys) if k.startswith(pre)] == []
    assert sum(k.startswith(pre) for k in twin.state_dict()) == 6
