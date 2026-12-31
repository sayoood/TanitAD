"""MM 2026-12-02 ~23:08Z. Pins the history-slot ctx of the real forecast dump to the TRAINER-LOADED trunk (as forecast_train.py:455), never the planner instance.
Why (MEASURED, vagt/dump/diag/ctx_diag_cuda.json): identical weights, yet on cuda bf16 the planner instance differs from the trainer-loaded one by up to 0.0156.
Deliberate-regression arm: the same check on the source with the planner instance swapped back must FAIL."""
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import forecast_dump as FD  # noqa: E402


def ok(src: str) -> bool:
    return "visual_ctx(self.src._trainer_model(self.device)" in src and "visual_ctx(self.src.planner.model" not in src


def test_history_slot_ctx_uses_the_trainer_loaded_trunk():
    assert ok(inspect.getsource(FD.RealHistCtx.slot_ctx))


def test_regression_planner_instance_fails():
    src = inspect.getsource(FD.RealHistCtx.slot_ctx)
    bad = src.replace("visual_ctx(self.src._trainer_model(self.device)", "visual_ctx(self.src.planner.model")
    assert bad != src and not ok(bad)
