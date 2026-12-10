"""The trainer records the BUILT dose controllers in config.json (MM 2026-12-10).

WHY (MEASURED on Thor, nt-r10wps-s0 launched 2026-12-10T13:04:26Z at 36e701ca): the run's argv carries the PREREG_R10WPS Amendment-2 dose controller
(`--r10-dose-terms r10_wps ...`) and the launch gate's G-DVB proved it built, but `config.json` had NO key naming it -- the first firing in
`metrics.jsonl` (step 12,500) was the only record. A run record that cannot say which controller dosed it is not a run record.

* OFF: no key at all (a default config.json is unchanged key for key).
* ON: `dose_controllers.<kind>` = the controller's own `config()` + `built` + the class name, for the generic R10, R10-BEV and K2DC controllers.
* REACH: `train()` writes the block into the config dict, from the three controllers it builds (source check with a same-breath control).
* MUTATION: a copy of the module whose stamp drops the generic controller must FAIL the ON check.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "scripts", HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import refc_v3_train as T  # noqa: E402
from tanitad.train import bev_dose_ctl as BDC  # noqa: E402
from tanitad.train import map_dose_ctl as MDC  # noqa: E402
from tanitad.train import r10_dose_wire as W  # noqa: E402

BASE = ["--arm", "hier", "--out", "z", "--log-every", "2", "--steps", "10", "--r10-bev-sem", "--w-r10-bev-sem", "1.0", "--w-map-hires", "1.0",
        "--r10-bev-labels", "/x/l.npz", "--r10-bev-labels-md5", "0" * 32]
ONE = ["--r10-dose-terms", "r10_bev_sem", "--r10-dose-band", "0.3,0.3", "--r10-dose-every", "2", "--r10-dose-w-hi", "1000"]


def _parse(extra=()):
    return T.build_parser().parse_args(list(BASE) + list(extra))


def test_off_adds_no_key():
    a = _parse()
    assert W.controller_for(a, T.TRAJ_WEIGHT) is None
    assert W.config_stamp(k2dc=None, r10_bev=None, r10=None) == {}
    assert W.config_stamp() == {}


def test_on_records_the_generic_controller_config_exactly():
    a = _parse(ONE)
    W.pin_args(a, T.TRAJ_WEIGHT)
    c = W.controller_for(a, T.TRAJ_WEIGHT)
    s = W.config_stamp(r10=c)
    assert list(s) == ["dose_controllers"] and list(s["dose_controllers"]) == ["r10_generic"]
    rec = s["dose_controllers"]["r10_generic"]
    assert rec["built"] is True and rec["controller"] == "ShareDoseController"
    assert {k: v for k, v in rec.items() if k not in ("built", "controller")} == c.config()
    assert rec["every"] == 2 and list(rec["terms"]) == ["r10_bev_sem"] and rec["terms"]["r10_bev_sem"]["w_hi"] == 1000.0


def test_on_records_the_k2dc_design_controllers_too():
    k = MDC.MapDoseController(0.10, 250, "trunk", 0.1, 10.0, 2.0)
    b = BDC.TermDoseController(0.10, 500, "trunk", 16.5, 23.1, 19.8)
    s = W.config_stamp(k2dc=k, r10_bev=b)["dose_controllers"]
    assert set(s) == {"k2dc_map", "r10_bev"}
    assert s["r10_bev"]["w_init"] == 19.8 and (s["r10_bev"]["lo"], s["r10_bev"]["hi"]) == (16.5, 23.1) and s["r10_bev"]["every"] == 500
    assert s["k2dc_map"]["controller"] == "MapDoseController" and s["r10_bev"]["controller"] == "TermDoseController"


def test_train_writes_the_block_from_the_three_built_controllers():
    src = Path(T.__file__).read_text(encoding="utf-8").replace("\r", "")
    call = "**_r10d.config_stamp(k2dc=_dose, r10_bev=_bdose, r10=_rdose)"
    assert src.count(call) == 1
    body = src[src.index("\ndef train(args)"):src.index("\ndef main(")]
    assert call in body
    i = body.index(call)
    for name in ("_dose = _mdc.controller_for(args)", "_bdose = _bdc.controller_for(args)", "_rdose = _r10d.controller_for(args, TRAJ_WEIGHT)"):
        assert 0 <= body.index(name) < i, name                     # built BEFORE the config dict reads them
    assert body.count('"r10_wps_warm_restart": _r10w_warm,') == 1   # same-breath control: the probe reads the real config dict


def test_mutation_dropping_the_generic_controller_goes_red():
    src = Path(W.__file__).read_text(encoding="utf-8")
    bad = src.replace('("r10_generic", r10)', '("r10_generic", None)')
    assert bad != src
    m = types.ModuleType("r10_dose_wire_mut")
    m.__dict__["__name__"] = "r10_dose_wire_mut"
    exec(compile(bad, "r10_dose_wire_mut", "exec"), m.__dict__)
    c = W.controller_for(_parse(ONE), T.TRAJ_WEIGHT)
    assert W.config_stamp(r10=c) != {}
    assert m.config_stamp(r10=c) == {}                              # the mutant records nothing: the ON check above would fail
