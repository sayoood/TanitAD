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
    return "VT.visual_ctx(self.planner.model, img.to(device), cal)" in src and "torch.no_grad()" in src and "(self.amp or contextlib.nullcontext)()" in src \
        and src.index("torch.no_grad()") < src.index("visual_ctx")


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


def test_per_sample_calib_without_calib_is_refused():
    class P:
        per_sample_calib = True
        class model:  # noqa: N801
            class cfg:
                cameras = ("a",)
    s = D._TrainerRouteMixin()
    s.calib_path = None
    with pytest.raises(D.Refused):
        s._setup_trainer_route(P)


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
    p.VT, p._calib = src.VT, None
    p.planner = type("PL", (), {"model": src.model})()
    p.amp = lambda: torch.autocast("cpu", dtype=torch.bfloat16)
    img = src._img("logA", "t1")
    got = p._trainer_ctx("logA", img, "cpu")
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        ref = src.VT.visual_ctx(src.model, img, None)       # RealTrainerCtx-style
    assert torch.equal(got, ref)
    assert not torch.equal(got.float(), tap32.float())
