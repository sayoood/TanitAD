"""The box-overfit harness replays every model-side attach train() makes, or this file names why it does not (MM 4a3d05, 2026-12-15).

WHY: the harness builds the launch model BY HAND (`g_box_overfit.TrainerAdapter._build_model` / `_build_items`), so every new train()-side attach has to be copied
into it. Five times it was not, and each time the miss surfaced only as a refused binding run on Thor, after the launch commit was cut: B3 (`_bbf.attach`, 2026-11-03),
C8 (`_pwf.attach`, 2026-11-07), K2DC (`_mdc.controller_for`, 2026-11-13), R10-SCR (`_r10s.attach`, 2026-12-07) and S3 L8 (`model.r10_attach` +
`_r10str.attach_dataset`, 2026-12-15, `D-S3-GBO-L8-1`). This census moves the miss to the test suite: an attach-like call in train() that the harness neither makes
nor DECLARES (below, with its reason) is RED.

* (a) every attach-like call of train() is made by the harness or declared in NOT_REPLAYED;
* (b) no stale declaration: each NOT_REPLAYED key is still called in train() and is not also made by the harness;
* (c) RED (mutation): with the S3 lines (or B3's) removed from a COPY of the harness, (a) names exactly the removed calls;
* (d) CONTROL: the census sees the calls at all (a census that reads nothing would pass (a) on any harness).

Scope: the census is by NAME (`<module alias>.<attach-like method>`, `model.<method>`), not by argument or order; a call made under a different condition is not
caught here (that is G-DVB's job on the real argv). AST only: no torch import.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

STACK = Path(__file__).resolve().parents[1]
TRAINER = STACK / "scripts" / "refc_v3_train.py"
HARNESS = STACK / "scripts" / "g_box_overfit.py"
ATTACH = re.compile(r"^(attach|attach_[a-z_]+|r10_attach|controller_for)$")
HARNESS_FNS = ("_build_model", "_build_items")

#: train()-side attaches the harness deliberately does NOT make. Each reason names why; "KNOWN GAP" marks one an argv could need (it would be refused by G-DVB
#: in the binding run, as the five misses were): replay it before binding an arm that declares the lever.
NOT_REPLAYED = {
    "_bda.attach": "refcv9 C3 training-only depth head: its flags are stripped from the build argv (`strip_aux`, AUX_FLAGS); the record stamps it",
    "_bda.attach_dataset": "refcv9 C3: the depth targets of the stripped head",
    "_p3f.attach": "refcv9 C4 training-only B2 / B2c heads: stripped (`strip_aux`)",
    "_p3f.attach_dataset": "refcv9 C4: the targets of the stripped heads",
    "_bw.attach": "refcv9 T1 temporal BEV warp: stripped (`strip_t1`); the record stamps `bev_warp_flags_not_built`",
    "_bw.attach_dataset": "refcv9 T1: the history of the stripped warp",
    "_r10b.attach": "refcv10 R10-BEV training-only head: stripped (`strip_r10`); the record stamps `r10_heads_not_certified`",
    "_r10b.attach_dataset": "refcv10 R10-BEV: the labels of the stripped head",
    "_r10w.attach": "refcv10 R10-WPS training-only heads: stripped (`strip_r10`)",
    "_r10w.attach_dataset": "refcv10 R10-WPS: the labels of the stripped heads",
    "_bdc.controller_for": "refcv10 R10-BEV dose: its --r10-bev-share-* flags go with the stripped head (`R10_TRAINONLY`)",
    "_r10d.controller_for": "refcv10 P4 dose: its flags go with the stripped R10 heads; a dose naming a built term is refused (`strip_r10`)",
    "_fam1.attach_anchor": "FAM-1 FL2 theta_0 anchor: train()-only (the harness replays `_fam1.attach_weight`, the attribute G-DVB reads)",
    "_r9ph.attach": "refcv9 C10 photometric jitter: a training-loop augmentation, no parameter and no state_dict key",
    "_r9af.attach": "KNOWN GAP (UNVERIFIED): refcv9 --r9-alloc-force-schedule, a training-loop schedule; not replayed",
    "_f1.attach": ("KNOWN GAP (UNVERIFIED): refcv9 F1 --w-map-pv-aux weight attribute; the harness builds the branch's fpn / pv_aux through MapHiresConfig but "
                   "does not attach the weight"),
    "_r10rh.attach_dataset": "KNOWN GAP: refcv10 P7(b)+(c) R10-REDHOLD label patch; no harness replay",
    "_r10rh.attach_model": "KNOWN GAP: refcv10 P7(b)+(c) R10-REDHOLD, the attribute G-DVB reads; an argv declaring it would be refused at the harness's G-DVB",
    "_r10l.attach_dataset": "KNOWN GAP: refcv10 P7(d) R10-LIGHT label patch; no harness replay",
    "_r10l.attach_model": "KNOWN GAP: refcv10 P7(d) R10-LIGHT, the attribute G-DVB reads; an argv declaring it would be refused at the harness's G-DVB",
    "_rlt.attach": ("KNOWN GAP: refcv10 R10-RL trainer mode (`refcv10_rl_train.attach`: freeze to the gen list, LEGAL stamp, `_r10rl_cfg`); the RL pilot is a fine-tune "
                    "from A1X-C with no box-overfit record (its gate profile r10rl, WP-B4, names its own checks); an argv with `--r10-rl` would be refused at the harness's G-DVB"),
}


def _chain(f) -> list:
    parts = []
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        parts.append(f.id)
    return list(reversed(parts))


def _calls(fn, alias: dict) -> set:
    out = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and ATTACH.match(n.func.attr):
            c = _chain(n.func)
            if not c:
                continue
            c = [alias.get(c[0], c[0])] + c[1:]
            if c[0] == "tr":                       # the harness reaches the trainer's module aliases as `tr.<alias>`
                c = c[1:]
            out.add(".".join(c))
    return out


def trainer_calls(src: str) -> set:
    train = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "train")
    return _calls(train, {})


def harness_calls(src: str) -> set:
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "TrainerAdapter")
    out: set = set()
    for f in cls.body:
        if isinstance(f, ast.FunctionDef) and f.name in HARNESS_FNS:
            out |= _calls(f, {"m": "model"})
    return out


def missing(trainer_src: str, harness_src: str) -> list:
    return sorted(trainer_calls(trainer_src) - harness_calls(harness_src) - set(NOT_REPLAYED))


def _src(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def test_a_every_trainer_attach_is_replayed_or_declared():
    miss = missing(_src(TRAINER), _src(HARNESS))
    assert miss == [], (f"train() makes {miss} but g_box_overfit.TrainerAdapter never does: replay it in `_build_model` / `_build_items` exactly as train() "
                        f"does (the binding run's G-DVB will refuse the argv otherwise), or declare it in NOT_REPLAYED with the reason")


def test_b_no_stale_declaration():
    t, h = trainer_calls(_src(TRAINER)), harness_calls(_src(HARNESS))
    assert sorted(set(NOT_REPLAYED) - t) == []                 # a declaration for a call train() no longer makes
    assert sorted(set(NOT_REPLAYED) & h) == []                 # declared "not replayed" but the harness makes it
    assert all(str(v).strip() for v in NOT_REPLAYED.values())


def test_c_RED_the_S3_and_B3_misses_are_named():
    src = _src(HARNESS)
    s3 = ["        if m.r10_attach(a):\n", "            self.dataset_record[\"r10_str\"] = tr._r10str.attach_dataset("]
    for line in s3:
        assert src.count(line) == 1, line
    mut = src.replace(s3[0], "        if {}:\n").replace(s3[1], "            self.dataset_record[\"r10_str\"] = dict(")
    assert missing(_src(TRAINER), mut) == ["_r10str.attach_dataset", "model.r10_attach"]
    b3 = "        tr._bbf.attach(m, a)\n"
    assert src.count(b3) == 1
    assert missing(_src(TRAINER), src.replace(b3, "        pass\n")) == ["_bbf.attach"]


def test_d_CONTROL_the_census_sees_the_calls():
    t, h = trainer_calls(_src(TRAINER)), harness_calls(_src(HARNESS))
    assert len(t) >= 29
    assert {"_bbf.attach", "_pwf.attach", "_bc5.attach", "_mgs.attach", "_fam1.attach_weight", "_mdc.controller_for", "_r10s.attach", "model.r10_attach",
            "_r10str.attach_dataset"} <= h
