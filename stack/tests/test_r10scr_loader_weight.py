"""R10-SCR: the eval loader carries the scorer's loss weight `_w_r10`, as train() sets it before the launch gate's capture point.

WHY (MEASURED, Thor gate at 1fd86c8c, 2026-12-08T07:40Z): after the capture-point fix moved `_r10_setup` (labeller object + `_w_r10`) ahead
of the data source, G-EVAL -- which compares every `_w_*` attribute of the trainer-captured model and the eval loader's build
(`launch_gate.py` eval_identity, the `model attribute` loop) -- refused: `model attribute _w_r10: trainer 1.0 vs loader '<absent>'`.
The same G-EVAL, re-run alone on Thor against that gate's own smoke checkpoint with this loader line added, read PASS (`_w_r10` 1.0 == 1.0,
state_dict 1,171 == 1,171 keys, 0 differ): FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-08-r10scr-capture-fix/geval_1fd86c8c/.

* (a) the loader sets `model._w_r10` inside its R10-SCR block, from the same config the heads come from (`_r10s.config_from_args`);
* (b) the trainer sets it from the same flag, so the two values agree by construction for any `--w-r10-scorer`;
* (c) RED: a copy of the loader without the line fails (a) -- the shape of the measured G-EVAL refusal;
* (d) the loss never reads it without a labeller (the guard is `model.training and model._r10_labeller is not None`), so the eval build stays inert.
"""
from __future__ import annotations

import re
from argparse import Namespace
from pathlib import Path

import pytest

STACK = Path(__file__).resolve().parents[1]
LOADER = STACK / "tanitad" / "eval" / "refcv7_loader.py"
TRAINER = STACK / "scripts" / "refc_v3_train.py"
LINE = "model._w_r10 = float(_r10_cfg.w)"


def _r10_block(src: str) -> str:
    """The loader's R10-SCR block: from the attach call to the strict load."""
    i = src.index("_r10_cfg = _r10s.attach(model, args)")
    j = src.index("model.load_state_dict(", i)
    return src[i:j]


def _loader_sets_weight(src: str) -> bool:
    blk = _r10_block(src)
    k = blk.find("if _r10_cfg.enabled:")
    return k >= 0 and LINE in blk[k:]


def test_a_the_loader_sets_the_scorer_weight_inside_its_r10_block():
    assert _loader_sets_weight(LOADER.read_text(encoding="utf-8"))


def test_b_trainer_and_loader_derive_the_weight_from_the_same_flag():
    from tanitad.refs import refcv10_scorer as S
    tr = TRAINER.read_text(encoding="utf-8")
    assert "model._w_r10 = float(args.w_r10_scorer)" in tr
    for w in (1.0, 0.25, 3.0):
        a = Namespace(online_pdm_scorer=True, w_r10_scorer=w, r10_scorer_hidden=256, seed=0, r10_label_backend="pdm")
        assert S.config_from_args(a).w == float(a.w_r10_scorer)


def test_c_RED_a_loader_without_the_line_fails_the_pin():
    src = LOADER.read_text(encoding="utf-8")
    cut = "\n".join(ln for ln in src.splitlines() if LINE not in ln)
    assert cut != src.replace("\r\n", "\n")
    assert not _loader_sets_weight(cut)


def test_d_the_loss_reads_the_weight_only_in_a_training_forward_with_a_labeller():
    tr = TRAINER.read_text(encoding="utf-8")
    m = re.search(r"if model\.training and getattr\(model, \"_r10_labeller\", None\) is not None:\s*\n\s*_l10, _t10 = _r10s\.scorer_loss", tr)
    assert m, "the R10-SCR loss guard changed: re-check that the eval build's `_w_r10` stays inert"
