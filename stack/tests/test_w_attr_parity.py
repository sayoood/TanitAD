"""Every `_w_*` loss weight the trainer sets on the model, the eval loader sets too -- the CLASS behind the 1fd86c8c G-EVAL refusal.

WHY (MEASURED, Thor gate at 1fd86c8c, 2026-12-08T07:40Z): launch_gate G-EVAL (`eval_identity`, the `model attribute` loop) compares
every `_w_*` attribute of the trainer-captured model with the eval loader's build, and refused on
`model attribute _w_r10: trainer 1.0 vs loader '<absent>'` -- found only at the gate, ~1 h of Thor and a full re-cycle after the bind.
`test_r10scr_loader_weight.py` pins that ONE name. This census pins the class, so a new weight set by the trainer alone goes RED in the
suite, before any bind (MEASURED at 91c91255: 12 literal names in each file, identical sets).

* (a) the `_w_*` names the trainer sets on `model` (assignment or `setattr` with a literal name) == those the loader sets;
* (b) non-vacuous: each census finds >= 12 names and includes the known `_w_r10` (a census that reads 0 == 0 would pass (a));
* (c) the attach-module weights (`_w_r10_bev_sem` via `refcv10_bevsem.WEIGHT_ATTR`, `_w_r10_wps`) come from the SAME attach calls in both
      builds: `_r10b.attach(model, args)` and `_r10w.attach(model, args)` appear in the trainer and in the loader;
* (d) RED arms: the loader minus its `_w_r10` line, the trainer plus a new `_w_new_term`, and the loader minus its `_r10w.attach` call
      each fail (a) or (c).

Post-capture weights: the trainer re-sets `_w_map_hires` (K2DC dose), `_w_r10_bev_sem` and `_w_traj` (dose controllers) after
`_dvb.refuse_on_mismatch(... where="train")`, which is after the gate's capture point. The first is in both censuses already; the other two
are set through shared modules (`setattr(model, _bdc.WEIGHT_ATTR, ...)`, `_r10d.sync_weights`), which a literal census does not read,
and the captured model does not carry them either. A future post-capture-only LITERAL name in the trainer would read as a false RED here:
move it, or set it in the loader too.
LIMIT: a name built at run time (`setattr(model, f"_w_{k}", ...)`) is invisible to this census. G-EVAL on the real smoke stays the
authoritative check; this is the early warning that runs in the suite, before the bind.
"""
from __future__ import annotations

import ast
from pathlib import Path

STACK = Path(__file__).resolve().parents[1]
LOADER = STACK / "tanitad" / "eval" / "refcv7_loader.py"
TRAINER = STACK / "scripts" / "refc_v3_train.py"
ATTACH_CALLS = ("_r10b.attach(model, args)", "_r10w.attach(model, args)")


def _w_census(src: str) -> set[str]:
    """`_w_*` attribute names set on the name `model`: `model._w_x = ...` (also tuple, annotated and augmented targets) and
    `setattr(model, "_w_x", ...)` with a literal string."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr" and len(node.args) >= 2
              and isinstance(node.args[0], ast.Name) and node.args[0].id == "model"
              and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)
              and node.args[1].value.startswith("_w_")):
            names.add(node.args[1].value)
            continue
        else:
            continue
        for t in targets:
            for e in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]):
                if (isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == "model"
                        and e.attr.startswith("_w_")):
                    names.add(e.attr)
    return names


def _diff(trainer_src: str, loader_src: str) -> dict[str, list[str]]:
    t, lo = _w_census(trainer_src), _w_census(loader_src)
    return {"trainer_only": sorted(t - lo), "loader_only": sorted(lo - t)}


def _src(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def test_a_trainer_and_loader_set_the_same_w_names():
    d = _diff(_src(TRAINER), _src(LOADER))
    assert d == {"trainer_only": [], "loader_only": []}, (
        f"G-EVAL compares every `_w_*` attribute of the captured trainer model and the loader build: {d}. "
        "Set the weight in tanitad/eval/refcv7_loader.py from the same flag (see test_r10scr_loader_weight.py), or explain here why not.")


def test_b_the_census_is_not_vacuous():
    for p in (TRAINER, LOADER):
        names = _w_census(_src(p))
        assert len(names) >= 12, (p.name, sorted(names))
        assert "_w_r10" in names, (p.name, sorted(names))


def _missing_attach(src: str) -> list[str]:
    return [c for c in ATTACH_CALLS if c not in src]


def test_c_the_attach_module_weights_come_from_the_same_calls_in_both_builds():
    for p in (TRAINER, LOADER):
        miss = _missing_attach(_src(p))
        assert miss == [], f"{p.name} lost {miss}: the `_w_*` those set would exist in one build only"


def test_d1_RED_a_loader_without_the_r10_weight_line():
    lo = _src(LOADER)
    line = "model._w_r10 = float(_r10_cfg.w)"
    assert line in lo
    assert _diff(_src(TRAINER), lo.replace(line, "pass")) == {"trainer_only": ["_w_r10"], "loader_only": []}


def test_d2_RED_a_trainer_weight_the_loader_never_sets():
    tr = _src(TRAINER) + "\n\ndef _mutant(model):\n    model._w_new_term = 1.0\n"
    assert _diff(tr, _src(LOADER)) == {"trainer_only": ["_w_new_term"], "loader_only": []}
    tr2 = _src(TRAINER) + "\n\ndef _mutant(model):\n    setattr(model, \"_w_new_term\", 1.0)\n"
    assert _diff(tr2, _src(LOADER))["trainer_only"] == ["_w_new_term"]


def test_d3_RED_a_loader_without_the_wps_attach():
    lo = _src(LOADER)
    call = "tr." + ATTACH_CALLS[1]
    assert call in lo
    assert _missing_attach(lo) == []
    assert _missing_attach(lo.replace(call, "pass")) == [ATTACH_CALLS[1]]
