"""tests for vagt_confirm.py.  CPU only.  Part A synthetic (always runs); part B reads the banked SMOKE=50 harness runs under vagt/confirm/work/{c1,perm}
(skipped if absent; they are produced by tests/make_test_picks.py + vagt_confirm.py seams + run_fam_chain_ds.sh, see CONFIRM_REPORT.md).
run:  C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q vagt/confirm/tests/test_confirm.py -p no:cacheprovider"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import vagt_confirm as C  # noqa: E402

TIP = str(HERE / "tip")
W = HERE / "work"


# ------------------------------------------------------------------------------------------------ A. synthetic
def _synth(n=6, shift=0.0):
    rng = np.random.RandomState(0)
    toks = np.array([f"{i:016x}" for i in range(n)])
    table = {t: {"tr": {m: list(rng.rand(64)) for m in C.METS}} for t in toks}
    pk = {"token": toks, "C1": rng.randint(0, 64, n), "VA": rng.randint(0, 64, n), "VA_r": rng.randint(0, 64, n)}
    lab = {"C1pick": "C1", "VA": "VA", "VAr": "VA_r"}
    rows = {t: {"arms": {a: {"tracked": {m: table[t]["tr"][m][int(pk[k][i])] + shift for m in C.METS}} for a, k in lab.items()}} for i, t in enumerate(toks)}
    return rows, pk, table


def test_ctrl_t_pass_on_full_population():
    rows, pk, table = _synth()
    r = C.ctrl_t(rows, pk, table, n_full=6)
    assert r["status"] == "PASS" and all(v["max_abs"] == 0.0 for v in r["arms"].values())


def test_ctrl_t_partial_is_never_pass():
    rows, pk, table = _synth()
    r = C.ctrl_t(rows, pk, table, n_full=7)               # population != full
    assert r["status"] == "PARTIAL"
    rows.pop(next(iter(rows)))                            # a missing harness row
    assert C.ctrl_t(rows, pk, table, n_full=6)["status"] == "PARTIAL"


def test_ctrl_t_tolerance_boundary():
    rows, pk, table = _synth()
    assert C.ctrl_t(_synth(shift=5e-7)[0], pk, table, n_full=6)["status"] == "PASS"       # 5e-7 < 1e-6
    assert C.ctrl_t(_synth(shift=2e-6)[0], pk, table, n_full=6)["status"] == "FAIL"                           # 2e-6 > 1e-6


def test_ctrl_t_missing_metric_cell_fails():
    rows, pk, table = _synth()
    t = next(iter(rows))
    del rows[t]["arms"]["VA"]["tracked"]["ddc"]
    assert C.ctrl_t(rows, pk, table, n_full=6)["status"] == "FAIL"


def test_ctrl_t_regression_arm_discriminates():
    rows, pk, table = _synth()
    assert C.ctrl_t_red(rows, pk, table)["fails_as_required"]


def test_ctrl_t_stale_rows_against_altered_picks_fail():
    rows, pk, table = _synth()
    alt = dict(pk)
    alt["VA"] = (pk["VA"] + 7) % 64                       # picks changed, harness rows NOT recomputed
    r = C.ctrl_t(rows, alt, table, n_full=6)
    assert r["status"] == "FAIL" and r["arms"]["C1pick"]["max_abs"] == 0.0 and r["arms"]["VA"]["max_abs"] > 0


class _P:
    @staticmethod
    def fam_direction(m):
        return "higher" if "accuracy" in m else "lower"


def test_delta_adverse_polarity():
    assert C._delta_adverse("x.accuracy", {"point": -1, "ci95": [-2, -0.1]}, _P) is True
    assert C._delta_adverse("x.accuracy", {"point": -1, "ci95": [-2, 0.1]}, _P) is False      # CI straddles 0: not separated
    assert C._delta_adverse("endpoint_error_m", {"point": 1, "ci95": [0.1, 2]}, _P) is True
    assert C._delta_adverse("lateral_offset_m", {"point": 1, "ci95": [0.1, 2]}, _P) is None     # signed offset: undecidable, never adverse
    assert C._delta_adverse("abs_lateral_offset_m", {"point": 1, "ci95": [0.1, 2]}, _P) is True


def test_walk_deltas_and_zero():
    o = {"a": {"b": {"point": 0.0, "ci95": [0.0, 0.0], "separated": False}}, "c": {"point": 1.0, "ci95": [0.5, 1.5]}}
    got = dict(C._walk_deltas(o))
    assert set(got) == {"/a/b", "/c"} and C._is_zero(got["/a/b"]) and not C._is_zero(got["/c"])


def test_build_seams_refuses_subset_and_bad_picks(tmp_path):
    z = np.load(C.V.NT_PROPOSALS, allow_pickle=False)
    tok, bp = z["token"].astype(str), z["pick"].astype(int)
    np.savez(tmp_path / "p.npz", tokens=tok[:10], VA=bp[:10], VA_r=bp[:10])
    with pytest.raises(SystemExit, match="cover 10 of 12146"):
        C.build_seams(tmp_path / "p.npz", tmp_path / "o")
    np.savez(tmp_path / "q.npz", tokens=tok, VA=np.full(len(tok), 64), VA_r=bp)
    with pytest.raises(SystemExit, match="outside"):
        C.build_seams(tmp_path / "q.npz", tmp_path / "o2")
    np.savez(tmp_path / "r.npz", tokens=tok, VA=bp)
    with pytest.raises(SystemExit, match="lacks"):
        C.build_seams(tmp_path / "r.npz", tmp_path / "o3")


def test_shifted_list_is_45_in_4_logs():
    d = json.loads((HERE / "TIME_SHIFTED_NAVTEST.json").read_text())
    assert d["n_checked"] == 12146 and d["n_shifted"] == 45 and d["n_logs_with_shift"] == 4 and not d["unmapped"]
    ex = json.loads(Path("E:/Projects/TanitAD-artifacts/agentlab/build/ctrl_obs_v2_lag0.json").read_text())["examples"]
    assert all(e in d["tokens"] for e in ex)               # the 10 examples ctrl_obs_v2 saved are inside the regenerated list


# ------------------------------------------------------------------------------------------------ B. banked smoke runs
needs_c1 = pytest.mark.skipif(not ((W / "c1" / "fam_smoke50" / "fam.DONE").exists() and Path(TIP).exists()), reason="smoke run absent")
needs_perm = pytest.mark.skipif(not ((W / "perm" / "fam_smoke50" / "fam.DONE").exists() and Path(TIP).exists()), reason="smoke run absent")


@needs_c1
def test_c1_against_c1_ctrl_t_and_every_family_delta_exactly_zero(tmp_path):
    r = C.confirm(W / "c1", "fam_smoke50", TIP, tmp_path)
    ct = r["CTRL-T"]
    assert ct["status"] == "PARTIAL" and ct["n_scored_every_arm"] == 50                  # a 50-token smoke is never PASS
    assert all(v["pass_on_compared"] and v["max_abs"] == 0.0 for v in ct["arms"].values())    # harness == table at C1's picks, EXACTLY
    assert ct["regression_control"]["fails_as_required"]
    for arm in ("VA", "VAr_reported"):
        f = r["families"][arm]
        assert f["n_deltas"] >= 80 and f["n_deltas_exactly_zero_with_CI_0_0"] == f["n_deltas"]   # every delta point 0 with CI [0, 0]
        assert f["all_four_present"] and f["none_worse_on_binding_components"]
        assert f["families"]["STRATEGIC"]["present"] and "STALE" in f["families"]["STRATEGIC"]["fam_ci_strategic_block"]
    for arm in ("VA", "VAr_reported"):
        sq = r["families"][arm]["families"]["TACTICAL"]["selection_quality"]
        assert sq["status"] == "COMPUTED" and sq["n_tokens"] == 12146
        assert all(v["point"] == 0 and v["ci95"] == [0.0, 0.0] for v in sq["paired_vs_C1pick"].values())      # selection-quality delta C1 vs C1: exactly 0, CI [0,0]
    assert r["families"]["all_present_none_worse"] is False and r["families"]["full_population"] is False    # smoke can never feed the ADOPT rung
    assert json.loads((tmp_path / "external_ctrl_t.json").read_text()) == {}              # PARTIAL is omitted, not written as a non-PASS value


@needs_perm
def test_altered_picks_move_families_and_stale_table_fails(tmp_path):
    r = C.confirm(W / "perm", "fam_smoke50", TIP, tmp_path)
    va, vr = r["families"]["VA"], r["families"]["VAr_reported"]
    assert va["n_deltas_exactly_zero_with_CI_0_0"] < va["n_deltas"]                      # the permuted picks moved the family numbers
    assert vr["n_deltas_exactly_zero_with_CI_0_0"] == vr["n_deltas"]                      # VA-r kept C1's picks: still exactly 0
    sqv = va["families"]["TACTICAL"]["selection_quality"]["paired_vs_C1pick"]
    assert any(v["point"] != 0 for v in sqv.values())                                     # the permuted picks moved selection quality
    assert all(v["point"] == 0 for v in vr["families"]["TACTICAL"]["selection_quality"]["paired_vs_C1pick"].values())
    assert r["CTRL-T"]["arms"]["VA"]["max_abs"] == 0.0                                    # rows recomputed by the harness on the altered seam equal the table
    pk = dict(np.load(W / "perm" / "seams" / "picks.npz"))
    rows_c1, _ = C.read_pass_rows(str(W / "c1" / "fam_smoke50" / "pass" / "rows_s*.jsonl"))   # harness output of the ORIGINAL picks
    stale = C.ctrl_t(rows_c1, pk, C.load_table_rows())
    assert stale["status"] == "FAIL" and stale["arms"]["VA"]["max_abs"] > 0.5 and stale["arms"]["C1pick"]["max_abs"] == 0.0


@needs_c1
def test_selection_quality_is_blocking(tmp_path):
    import shutil
    shutil.copytree(W / "c1" / "fam_smoke50", tmp_path / "fam_smoke50", ignore=shutil.ignore_patterns("tactical_selq"))
    P = C._load_p5c(TIP)
    f = C.families_report(tmp_path / "fam_smoke50", "VA", P)
    t = f["families"]["TACTICAL"]
    assert t["selection_quality"]["status"] == "NOT COMPUTED" and t["present"] is False and f["all_four_present"] is False
    assert t["instrument_blocks_not_computed"]["goal_setting"]["blocking"] is False


def test_selq_tables_one_matrix_three_picks(tmp_path):
    import shutil
    if not (W / "c1" / "seams" / "picks.npz").exists():
        pytest.skip("no seams")
    (tmp_path / "seams").mkdir()
    shutil.copy(W / "perm" / "seams" / "picks.npz", tmp_path / "seams" / "picks.npz")
    info = C.build_selq_tables(tmp_path)
    a, b = (np.load(tmp_path / "selq" / f"selq_{x}.npz") for x in ("C1pick", "VA"))
    assert np.array_equal(a["pdms"], b["pdms"]) and (a["pick"] != b["pick"]).sum() == 50 and info["n_tokens"] == 12146
