"""MM 2026-12-02. Pins the head-input route change in vagt_dump (tap -> trainer function VT.visual_ctx under the trainer amp).

(a) source pins: in NavtestSource.records and Hc40Source.records the yielded "ctx" is the trainer-route value (self._trainer_ctx), the scene_proj hook value is yielded
    only as "ctx_tap"; _trainer_ctx calls VT.visual_ctx under torch.no_grad() + self.amp.
(b) deliberate-regression arms: the same check on a mutated source (route line deleted / ctx swapped back to the tap) must FAIL.
(c) functional (cpu, fixture trunk): under a casting amp (bf16 autocast) the trainer-route ctx differs from the fp32 tap and equals a RealTrainerCtx-style visual_ctx bit-for-bit.
"""
import inspect
import re
import sys
from pathlib import Path

import numpy as np  # noqa: E402
import pytest

DUMP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DUMP))
import vagt_dump as D  # noqa: E402

CALL = re.compile(r"ctx_tr = self\._trainer_ctx\(log, img, device\)")
TAP = re.compile(r'tap = self\.cap\["ctx"\]')          # MM 2026-12-02: the tap must be read BEFORE the trainer-route forward (its scene_proj call re-fires the hook)
YIELD_OK = re.compile(r'"ctx": ctx_tr, "ctx_tap": tap')
YIELD_BAD = re.compile(r'"ctx": self\.cap\["ctx"\]')


def route_ok(records_src: str) -> bool:
    c, y, tp = CALL.search(records_src), YIELD_OK.search(records_src), TAP.search(records_src)
    infer = records_src.find("planner.infer(")
    return bool(c and y and tp and not YIELD_BAD.search(records_src) and infer > 0 and infer < tp.start() < c.start())


def helper_ok(src: str) -> bool:
    """MM 2026-12-02 ~23:00Z: the head ctx runs on the TRAINER-LOADED trunk (m = self._trainer_model(device)), never on self.planner.model
    (diag/ctx_diag_cuda.json: identical weights, yet the planner instance differs on cuda by up to 0.0156)."""
    return "m = self._trainer_model(device)" in src and "VT.visual_ctx(m, img.to(device), cal)" in src and "self.planner.model" not in src \
        and "torch.no_grad()" in src and "(self.amp or contextlib.nullcontext)()" in src and src.index("torch.no_grad()") < src.index("visual_ctx")


def test_trainer_model_uses_the_trainers_loader_and_checks_the_shapes():
    src = inspect.getsource(D._TrainerRouteMixin._trainer_model)
    assert "self.VT.load_trunk(" in src and "raise Refused" in src and "state_dict()" in src


def test_regression_head_ctx_on_the_planner_instance_fails():
    src = inspect.getsource(D._TrainerRouteMixin._trainer_ctx)
    assert not helper_ok(src.replace("VT.visual_ctx(m, img.to(device), cal)", "VT.visual_ctx(self.planner.model, img.to(device), cal)"))


def test_finish_log_moves_the_trainer_trunk_off_the_gpu():
    for cls in (D.NavtestSource, D.Hc40Source):
        assert "self._trunk_to_cpu()" in inspect.getsource(cls.finish_log)


SOURCES = (D.NavtestSource, D.Hc40Source)


@pytest.mark.parametrize("cls", SOURCES)
def test_records_yield_the_trainer_route_ctx_and_only_tap_as_diagnostic(cls):
    assert route_ok(inspect.getsource(cls.records))


def test_trainer_ctx_helper_uses_visual_ctx_under_the_amp():
    assert helper_ok(inspect.getsource(D._TrainerRouteMixin._trainer_ctx))
    assert issubclass(D.NavtestSource, D._TrainerRouteMixin) and issubclass(D.Hc40Source, D._TrainerRouteMixin)


@pytest.mark.parametrize("cls", SOURCES)
def test_regression_route_line_removed_fails(cls):
    src = inspect.getsource(cls.records)
    broken = CALL.sub("ctx_tr = None", src)
    assert broken != src and not route_ok(broken)


@pytest.mark.parametrize("cls", SOURCES)
def test_regression_ctx_swapped_back_to_the_tap_fails(cls):
    src = inspect.getsource(cls.records)
    broken = YIELD_OK.sub('"ctx": self.cap["ctx"], "ctx_tap": tap', src)
    assert broken != src and not route_ok(broken)


@pytest.mark.parametrize("cls", SOURCES)
def test_regression_tap_read_after_the_trainer_forward_fails(cls):
    """MM 2026-12-02: reading the hook after _trainer_ctx would return the trainer-route value (the hook re-fires), so the diagnostic would always read 0."""
    src = inspect.getsource(cls.records)
    m = TAP.search(src)
    line = src[src.rfind("\n", 0, m.start()) + 1: src.find("\n", m.end()) + 1]
    c = CALL.search(src)
    cline_end = src.find("\n", c.end()) + 1
    broken = src.replace(line, "", 1)
    broken = broken[:broken.find("\n", CALL.search(broken).end()) + 1] + line + broken[broken.find("\n", CALL.search(broken).end()) + 1:]
    assert broken != src and cline_end > 0 and not route_ok(broken)


def test_regression_helper_without_device_move_fails():
    src = inspect.getsource(D._TrainerRouteMixin._trainer_ctx)
    assert not helper_ok(src.replace("img.to(device)", "img"))


def test_regression_helper_without_visual_ctx_or_amp_fails():
    src = inspect.getsource(D._TrainerRouteMixin._trainer_ctx)
    assert not helper_ok(src.replace("visual_ctx", "tap"))
    assert not helper_ok(src.replace("(self.amp or contextlib.nullcontext)()", "contextlib.nullcontext()"))


def test_runmeta_records_the_route():
    assert 'head_input_route' in inspect.getsource(D.dump_set)


class _Cal:                                                    # a CalibTable stand-in holding one log
    logs = {"in_table": None}

    def get(self, log):
        return np.full((1, 16), 2.0)


def _route(psc, table):
    import torch

    class P:
        per_sample_calib = psc
        _calib_cache = {}

        @classmethod
        def _calib_for(cls, log):
            cls._calib_cache[log] = torch.full((1, 1, 16), 7.0, dtype=torch.float64)
    s = D._TrainerRouteMixin()
    s.planner, s._calib, s._psc, s.calib_sources = P, (_Cal() if table else None), psc, {}
    return s


def test_calib_route_table_when_the_table_holds_the_log_else_the_planners_own():
    """MM 2026-12-02: calib_table_564.json holds 0 of the 136 navtest logs; a table-only route raised there.  Table row when present, else the planner's per-log calib."""
    s = _route(True, True)
    assert float(s._trainer_cal("in_table", "cpu")[0, 0, 0]) == 2.0 and s.calib_sources["in_table"] == "table"
    assert float(s._trainer_cal("navtest_log", "cpu")[0, 0, 0]) == 7.0 and s.calib_sources["navtest_log"] == "planner"
    s2 = _route(True, False)                                  # no table at all (forecast_dump builds the sources without one): the planner's calib everywhere
    assert float(s2._trainer_cal("in_table", "cpu")[0, 0, 0]) == 7.0
    s3 = _route(False, False)                                 # a non-per-sample checkpoint: no calib, as RealTrainerCtx
    assert s3._trainer_cal("x", "cpu") is None and s3.calib_sources["x"] == "none"


def test_regression_table_only_route_raises_on_a_navtest_log():
    s = _route(True, True)
    with pytest.raises(KeyError):
        np.asarray(s._calib.logs["navtest_log"])           # what the pre-fix table-only route did (CalibTable.get -> self.logs[log])


def test_functional_casting_amp_trainer_route_vs_fp32_tap():
    torch = pytest.importorskip("torch")
    try:
        src = D.FixtureSource({"logs": [["logA", ["t1"]]], "seed": 7})
        src.setup("cpu")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"fixture trunk unavailable: {e}")
    tap32 = src.tap_ctx("logA", "t1")                       # fp32 tap (no amp)

    class Probe(D._TrainerRouteMixin):
        pass
    p = Probe()
    p.VT, p._calib, p._psc, p.calib_sources = src.VT, None, False, {}
    p._tr_model = src.model                                 # the trainer-loaded trunk (here the fixture trunk; load_trunk is not called)
    p.planner = type("PL", (), {"model": src.model})()
    p.amp = lambda: torch.autocast("cpu", dtype=torch.bfloat16)
    img = src._img("logA", "t1")
    got = p._trainer_ctx("logA", img, "cpu")
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        ref = src.VT.visual_ctx(src.model, img, None)       # RealTrainerCtx-style
    assert torch.equal(got, ref)
    assert not torch.equal(got.float(), tap32.float())
