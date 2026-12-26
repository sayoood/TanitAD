"""MM 2026-12-03: the MemoryError retry around the HGB fit refits from scratch and returns the same answer; it is wired into R0."""
import pytest

import l7ns1_rerank as R1


def test_retry_returns_the_fit_after_memory_errors(monkeypatch):
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise MemoryError("synthetic")
        return ("ok", a, k)

    monkeypatch.setattr(R1, "_FIT_PREDICT_ORIG", flaky)
    monkeypatch.setattr(R1.time, "sleep", lambda s: None)
    assert R1._fit_predict_retry(1, seed=2) == ("ok", (1,), {"seed": 2})
    assert calls["n"] == 3


def test_retry_gives_up_and_reraises(monkeypatch):
    def always(*a, **k):
        raise MemoryError("synthetic")

    monkeypatch.setattr(R1, "_FIT_PREDICT_ORIG", always)
    monkeypatch.setattr(R1.time, "sleep", lambda s: None)
    with pytest.raises(MemoryError):
        R1._fit_predict_retry()


def test_wrapper_is_installed_in_the_l7ns0_module():
    assert R1.R0.fit_predict is R1._fit_predict_retry
