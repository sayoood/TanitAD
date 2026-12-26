"""WP17: the E-5 runner (`scripts/measure_r10_e5.py`) on the tiny A1-shaped rig `test_r10_leaks.py` uses.

  (a) the report carries every field; (b) ZERO CONTROL: with the mask at its cut scope (`all`) every attention mass and every swap / zero
  delta reads EXACTLY 0.0 and no sel_idx flips; (c) unmasked, the deltas are non-zero (the hooks reach the forward the runner uses);
  (d) RED arms: a forward that ignores the hooks is REFUSED, a hook aimed at the wrong rows makes the zero control fail, no situation
  query is refused; (e) determinism; (f) CLI refusals.  Run the WHOLE file, never `-k`."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import test_r10_l8_wiring as W  # noqa: E402
import test_r10_leaks as LK  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402

_spec = importlib.util.spec_from_file_location("measure_r10_e5", str(_HERE.parent / "scripts" / "measure_r10_e5.py"))
E5 = importlib.util.module_from_spec(_spec)
sys.modules["measure_r10_e5"] = E5
_spec.loader.exec_module(E5)

T = LK.T
base = LK.base
table = LK.table


def _forwards(cfg, m, seeds=(1, 2)):
    return [(lambda bt=W.batch(cfg, b=4, seed=s): W.fwd(cfg, m, bt)) for s in seeds]


def _run(T, base, table, mask=None):
    cfg, _m0, st = base
    cfg, m = LK._model(T, st, "live", table)
    if mask:
        m.set_tac_situation_mask(True, mask)
    return cfg, m


def test_a_report_carries_every_field_and_is_json(T, base, table):
    cfg, m = _run(T, base, table)
    rep = E5.measure_e5(m, _forwards(cfg, m))
    json.dumps(rep)
    assert rep["n_rows"] == 8 and rep["n_layers"] == 2 and len(rep["attn_mass"]) == 2
    assert len(rep["situation_queries"]) == 5 and len(rep["action_queries"]) == 16 and len(rep["tokens"]) == 5
    for a in rep["attn_mass"]:
        assert set(a) == {"mean", "max", "uniform_share"} and abs(a["uniform_share"] - 5 / 38) < 1e-12
    assert set(rep["interventions"]) == {"swap", "zero"}
    for kind, d in rep["interventions"].items():
        for k in E5.KEYS:
            assert set(d[k]) == {"max", "mean"} or "absent" in d[k], (kind, k, d[k])
        assert d["n_rows"] == 8 and 0.0 <= d["sel_idx_flip_frac"] <= 1.0
        assert d["sel_idx_flip_frac"] == d["sel_idx_rows_changed"] / 8.0


def test_b_zero_control_mask_all_reads_exactly_zero(T, base, table):
    cfg, m = _run(T, base, table, mask="all")
    rep = E5.measure_e5(m, _forwards(cfg, m))
    assert E5.zero_control_ok(rep)
    assert all(a["mean"] == 0.0 and a["max"] == 0.0 for a in rep["attn_mass"])
    checked = 0
    for kind, d in rep["interventions"].items():
        assert d["sel_idx_rows_changed"] == 0 and d["sel_idx_flip_frac"] == 0.0
        for k in E5.KEYS:
            if "max" in d[k]:
                assert d[k]["max"] == 0.0 and d[k]["mean"] == 0.0, (kind, k)
                checked += 1
    assert checked >= 6                                   # the control really inspected the lat/lon/traj keys of both kinds


def test_c_unmasked_deltas_are_nonzero_so_the_hooks_reach_the_runners_forward(T, base, table):
    cfg, m = _run(T, base, table)
    rep = E5.measure_e5(m, _forwards(cfg, m))
    assert not E5.zero_control_ok(rep)
    assert all(a["mean"] > 0.0 for a in rep["attn_mass"])
    for kind in ("swap", "zero"):
        d = rep["interventions"][kind]
        for k in ("tacv6_lat_logits", "tacv6_lon_logits", "r8_logp_lat3"):
            assert d[k]["max"] > 0.0 and 0.0 < d[k]["mean"] <= d[k]["max"], (kind, k, d[k])


def test_d_red_arms(T, base, table, monkeypatch):
    cfg, m = _run(T, base, table)
    bt = W.batch(cfg, b=4, seed=1)
    cached = W.fwd(cfg, m, bt)
    # RED 1: a forward that ignores the hooks (returns a precomputed output) -> the measurement is REFUSED, not reported as "no effect"
    with pytest.raises(E5.E5Refuse) as ei:
        E5.measure_e5(m, [lambda: cached])
    assert ei.value.why == "HOOKS_INERT"
    # RED 2: the intervention aimed at the wrong rows (five goal-token rows, not the situation rows) under the cut mask: the zero control FAILS
    cfg, mm = _run(T, base, table, mask="all")
    assert E5.zero_control_ok(E5.measure_e5(mm, _forwards(cfg, mm)))          # green first (the control reads 0.0)
    real = v3.tac_situation_query_index
    monkeypatch.setattr(v3, "tac_situation_query_index", lambda dec: [i for i in range(len(dec.tokens)) if i not in real(dec)][:5])
    bad = E5.measure_e5(mm, _forwards(cfg, mm))
    monkeypatch.setattr(v3, "tac_situation_query_index", real)
    assert not E5.zero_control_ok(bad)                                           # RED: wrong rows leak through the cut
    assert bad["interventions"]["swap"]["tacv6_lat_logits"]["max"] > 0.0
    # RED 3: no situation queries -> refused
    monkeypatch.setattr(v3, "tac_situation_query_index", lambda dec: [])
    with pytest.raises(E5.E5Refuse) as ei:
        E5.measure_e5(mm, _forwards(cfg, mm))
    assert ei.value.why == "NO_SITUATION_QUERIES"
    monkeypatch.setattr(v3, "tac_situation_query_index", real)
    # RED 4: a one-row batch cannot swap -> refused
    one = [lambda: W.fwd(cfg, m, W.batch(cfg, b=1, seed=1))]
    with pytest.raises(E5.E5Refuse) as ei:
        E5.measure_e5(m, one)
    assert ei.value.why == "BATCH_TOO_SMALL"
    # no hook survives any of it
    for ly in m.tac_decoder_v6.layers:
        assert not ly.self_attn._forward_pre_hooks and not ly.self_attn._forward_hooks


def test_e_two_runs_are_byte_identical(T, base, table):
    cfg, m = _run(T, base, table)
    a = json.dumps(E5.measure_e5(m, _forwards(cfg, m)), sort_keys=True)
    b = json.dumps(E5.measure_e5(m, _forwards(cfg, m)), sort_keys=True)
    assert a == b


def test_f_cli_refusals_print_the_marker_and_exit_nonzero(capsys, tmp_path):
    rc = E5.main(["--config", "x", "--ckpt", "y", "--out", str(tmp_path / "o.json"), "--split", "train"])
    assert rc == 2 and "ZZE5-REFUSE_BAD_ARG" in capsys.readouterr().out
    rc = E5.main(["--config", "x", "--ckpt", "y", "--out", str(tmp_path / "o.json"), "--n-windows", "1"])
    assert rc == 2 and "ZZE5-REFUSE_BAD_ARG" in capsys.readouterr().out
    assert not (tmp_path / "o.json").exists()
