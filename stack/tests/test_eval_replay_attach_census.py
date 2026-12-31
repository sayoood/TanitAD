"""The eval loader replays every model-side attach train() makes, or this file names why it does not (MM 4a3d05, 2026-12-15).

WHY: `tanitad/eval/refcv7_loader.py` rebuilds the trained model BY HAND before its strict load and its own G-DVB check, exactly like the box-overfit harness
(`test_box_replay_attach_census.py`, whose census functions this file reuses). A train()-side attach it misses surfaces as a refused G-EVAL at the launch gate
or as a refused read of a trained checkpoint (the K2DC controller, 2026-11-13, was missed by BOTH replays). This census makes the miss RED in the suite.

* (a) every attach-like call of train() is made somewhere in the loader module or declared in LOADER_NOT_REPLAYED;
* (b) no stale declaration (each key is still called by train() and not made by the loader);
* (c) RED (mutation): with the S3 line (`model.r10_attach(args)`) or the R10-SCR line removed from a COPY, (a) names exactly the removed call;
* (d) CONTROL: the census sees the loader's calls at all.

Scope: by NAME, over every top-level function of the loader module (the loader splits its build across helpers); not by argument, order or condition.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

STACK = Path(__file__).resolve().parents[1]
if str(STACK / "tests") not in sys.path:
    sys.path.insert(0, str(STACK / "tests"))

import test_box_replay_attach_census as C  # noqa: E402  (the census functions: _calls, trainer_calls)

TRAINER = STACK / "scripts" / "refc_v3_train.py"
LOADER = STACK / "tanitad" / "eval" / "refcv7_loader.py"

#: train()-side attaches the loader deliberately does NOT make. "KNOWN GAP" marks one a checkpoint could need: replay it before reading such an arm.
LOADER_NOT_REPLAYED = {
    "_bda.attach_dataset": "refcv9 C3: depth targets of a training-only head; the eval forward reads none",
    "_p3f.attach_dataset": "refcv9 C4: targets of the training-only B2 / B2c heads",
    "_r10b.attach_dataset": "refcv10 R10-BEV: labels of the training-only BEV semantic head",
    "_r10w.attach_dataset": "refcv10 R10-WPS: labels of the training-only waypoint-score heads",
    "_r10str.attach_dataset": "refcv10 S3 L8-C: strategic labels; the strategic loss runs only in a training forward (refcv10_str.loss_term)",
    "_fam1.attach_anchor": "FAM-1 FL2 theta_0 anchor: train()-only (the loader replays `_fam1.attach_weight`)",
    "_r9af.attach": "KNOWN GAP (UNVERIFIED): refcv9 --r9-alloc-force-schedule, a training-loop schedule; not replayed",
    "_f1.attach": "KNOWN GAP (UNVERIFIED): refcv9 F1 --w-map-pv-aux weight attribute; not replayed (the box harness has the same gap)",
    "_r10rh.attach_dataset": "refcv10 P7(b)+(c) R10-REDHOLD: a training-data patch",
    "_r10l.attach_dataset": "refcv10 P7(d) R10-LIGHT: training labels",
    "_r10rh.attach_model": "KNOWN GAP: refcv10 P7 R10-REDHOLD, the attribute G-DVB reads; a checkpoint trained with it would be refused by the loader's G-DVB",
    "_r10l.attach_model": "KNOWN GAP: refcv10 P7 R10-LIGHT, the attribute G-DVB reads; a checkpoint trained with it would be refused by the loader's G-DVB",
    "_rlt.attach": ("KNOWN GAP: a checkpoint trained with `--r10-rl` -- the loader does not call `_rlt.attach`, so its G-DVB refuses it loudly (`r10_rl`: declared on, "
                    "`model._r10rl_cfg` None); reading one needs `model._r10rl_eval_build` set and the LEGAL row stamped (WP-B2 part 2 / B3)"),
}


def loader_calls(src: str) -> set:
    out: set = set()
    for f in ast.parse(src).body:
        if isinstance(f, ast.FunctionDef):
            out |= C._calls(f, {"m": "model"})
    return out


def missing(trainer_src: str, loader_src: str) -> list:
    return sorted(C.trainer_calls(trainer_src) - loader_calls(loader_src) - set(LOADER_NOT_REPLAYED))


def _src(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def test_a_every_trainer_attach_is_replayed_by_the_loader_or_declared():
    miss = missing(_src(TRAINER), _src(LOADER))
    assert miss == [], (f"train() makes {miss} but refcv7_loader.py never does: replay it before the strict load exactly as train() does (G-EVAL and every "
                        f"read of such a checkpoint refuse otherwise), or declare it in LOADER_NOT_REPLAYED with the reason")


def test_b_no_stale_declaration():
    t, ld = C.trainer_calls(_src(TRAINER)), loader_calls(_src(LOADER))
    assert sorted(set(LOADER_NOT_REPLAYED) - t) == []
    assert sorted(set(LOADER_NOT_REPLAYED) & ld) == []
    assert all(str(v).strip() for v in LOADER_NOT_REPLAYED.values())


def test_c_RED_the_S3_and_R10_SCR_lines_are_named():
    src = _src(LOADER)
    s3 = "    _r10l8_rec = model.r10_attach(args)\n"
    scr = "    _r10_cfg = _r10s.attach(model, args)\n"
    assert src.count(s3) == 1 and src.count(scr) == 1
    assert missing(_src(TRAINER), src.replace(s3, "    _r10l8_rec = {}\n")) == ["model.r10_attach"]
    assert missing(_src(TRAINER), src.replace(scr, "    _r10_cfg = _r10s.config_from_args(args)\n")) == ["_r10s.attach"]


def test_d_CONTROL_the_census_sees_the_loader_calls():
    ld = loader_calls(_src(LOADER))
    assert {"_bbf.attach", "_pwf.attach", "_bc5.attach", "_mgs.attach", "_fam1.attach_weight", "_mdc.controller_for", "_r10s.attach",
            "model.r10_attach"} <= ld
    assert len(C.trainer_calls(_src(TRAINER))) >= 29
