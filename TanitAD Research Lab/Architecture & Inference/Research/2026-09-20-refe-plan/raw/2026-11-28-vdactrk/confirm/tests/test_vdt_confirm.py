"""tests for vdt_confirm.py.  CPU only.
Part A synthetic (always runs).  Part B reads banked SMOKE=50 harness runs:
  * work/identity, work/perm  -- VDT-labelled (VT / VTr) runs of `run_fam_chain_ds.sh` on test picks (tests/make_test_vdt_picks.py + vdt_confirm.py seams);
  * the VAGT runs under vagt/confirm/work/{c1,perm} (labels VA / VAr) exercise the SAME code with another label set.
Skipped if absent.  run:  C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q vdactrk/confirm/tests/test_vdt_confirm.py -p no:cacheprovider"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import vdt_confirm as C  # noqa: E402

TIP = str(HERE / "tip")
W = HERE / "work"
VW = Path("E:/Projects/TanitAD-artifacts/vagt/confirm/work")
ARMS = C.arm_map("VT_r")
VAGT_ARMS = {"C1pick": "C1", "VA": "VA", "VAr": "VA_r"}


# ------------------------------------------------------------------------------------------------ A. synthetic
def _synth(n=6, shift=0.0, arms=ARMS, vt="VT"):
    rng = np.random.RandomState(0)
    toks = np.array([f"{i:016x}" for i in range(n)])
    table = {t: {"tr": {m: list(rng.rand(64)) for m in C.METS}} for t in toks}
    pk = {"token": toks, **{k: rng.randint(0, 64, n) for k in set(arms.values())}}
    rows = {t: {"arms": {a: {"tracked": {m: table[t]["tr"][m][int(pk[k][i])] + shift for m in C.METS}} for a, k in arms.items()}} for i, t in enumerate(toks)}
    return rows, pk, table


def test_arm_map_labels():
    assert C.arm_map("VT_r") == {"C1pick": "C1", "VT": "VT", "VTr": "VT_r"}
    assert C.arm_map("VT_0") == {"C1pick": "C1", "VT": "VT", "VT0": "VT_0"}      # VT-r absent: VT-0 is the chain's second arm


def test_ctrl_t_pass_only_on_full_population():
    rows, pk, table = _synth()
    r = C.ctrl_t(rows, pk, table, ARMS, n_full=6)
    assert r["status"] == "PASS" and all(v["max_abs"] == 0.0 for v in r["arms"].values())
    assert C.ctrl_t(rows, pk, table, ARMS, n_full=7)["status"] == "PARTIAL"          # population != full: never PASS
    rows.pop(next(iter(rows)))
    assert C.ctrl_t(rows, pk, table, ARMS, n_full=6)["status"] == "PARTIAL"          # a missing harness row: never PASS


def test_ctrl_t_tolerance_boundary_and_missing_cell():
    _, pk, table = _synth()
    assert C.ctrl_t(_synth(shift=5e-7)[0], pk, table, ARMS, n_full=6)["status"] == "PASS"
    assert C.ctrl_t(_synth(shift=2e-6)[0], pk, table, ARMS, n_full=6)["status"] == "FAIL"
    rows = _synth()[0]
    del rows[next(iter(rows))]["arms"]["VT"]["tracked"]["ddc"]
    assert C.ctrl_t(rows, pk, table, ARMS, n_full=6)["status"] == "FAIL"


def test_ctrl_t_regression_arm_discriminates_and_stale_rows_fail():
    rows, pk, table = _synth()
    assert C.ctrl_t_red(rows, pk, table, ARMS)["fails_as_required"]
    alt = dict(pk)
    alt["VT"] = (pk["VT"] + 7) % 64                         # picks changed, harness rows NOT recomputed
    r = C.ctrl_t(rows, alt, table, ARMS, n_full=6)
    assert r["status"] == "FAIL" and r["arms"]["C1pick"]["max_abs"] == 0.0 and r["arms"]["VT"]["max_abs"] > 0


def test_csv_roundtrips_into_vdt_read_ctrl_t_and_missing_token_fails(tmp_path):
    """the CSV this stage writes is read by vdt_read.ctrl_t_from_csv: identity -> pass; a wrong pick -> fail; a missing token -> fail (not pending)."""
    rows, pk, table = _synth()
    toks = [str(t) for t in pk["token"]]
    n = C.write_harness_csv(tmp_path / "vt.csv", rows, toks, "VT")
    assert n == 6
    head = next(csv.reader(open(tmp_path / "vt.csv", encoding="utf-8")))
    assert head[0] == "token" and set(head[1:]) == set(C.VR._CSV_COLS)             # NAVSIM's column names, every one vdt_read knows
    ix = {t: i for i, t in enumerate(toks)}
    tab_all = {m: np.array([table[t]["tr"][m] for t in toks]) for m in C.METS}
    ok = C.VR.ctrl_t_from_csv(tmp_path / "vt.csv", toks, pk["VT"], ix, tab_all)
    assert ok["pass"] is True and ok["max_abs"] == 0.0 and ok["missing_tokens"] == 0 and len(ok["columns_compared"]) == 7
    bad = C.VR.ctrl_t_from_csv(tmp_path / "vt.csv", toks, (pk["VT"] + 1) % 64, ix, tab_all)       # regression arm
    assert bad["pass"] is False and bad["max_abs"] > 1e-6
    rows.pop(toks[0])
    C.write_harness_csv(tmp_path / "short.csv", rows, toks, "VT")
    sh = C.VR.ctrl_t_from_csv(tmp_path / "short.csv", toks, pk["VT"], ix, tab_all)
    assert sh["pass"] is False and sh["missing_tokens"] == 1


class _P:
    @staticmethod
    def fam_direction(m):
        m = m.lower()
        if "accuracy" in m:
            return "higher"
        if "bias" in m:
            return "magnitude"
        return "lower"


def _blk(present=True, **kw):
    return {"present": present, **kw}


def _rep(adverse_acc=False, bias_adverse=True):
    d = {"point": -1.0, "lo": -2.0, "hi": -0.5} if adverse_acc else {"point": -1.0, "lo": -2.0, "hi": 0.5}
    lon = {"present": True, "components": {"a.accuracy": {"diff": d, "adverse": adverse_acc}, "e_m": {"diff": {"point": 0.1, "lo": -0.2, "hi": 0.3}, "adverse": False},
                                           "speed_bias": {"diff": {"point": 1.0, "lo": 0.0, "hi": 2.0}, "adverse": bias_adverse}, "x_bias": {"diff": {"point": 0.0, "lo": 0.0, "hi": 0.0}, "adverse": None}}}
    ok = {"present": True, "components": {"c_m": {"diff": {"point": 0.0, "lo": 0.0, "hi": 0.0}, "adverse": False}}}
    tac = {"present": True, "components": {}, "command_adherence": {"paired_deltas": {"k.accuracy": {"point": 0.0, "ci95": [0.0, 0.0]}, "lateral_offset_bias": {"point": 0.0, "ci95": [0.0, 0.0]}}},
           "selection_quality": {"paired_vs_C1pick": {"regret_x100": {"point": 1.0, "ci95": [0.5, 1.5], "direction": "lower", "adverse": True},
                                                       "top1_rate_x100": {"point": 1.0, "ci95": [0.5, 1.5], "direction": "higher", "adverse": False}}}}
    st = {"present": True, "paired_deltas": {"s.accuracy": {"point": 0.0, "ci95": [-0.1, 0.1]}}}
    return {"families": {"LONGITUDINAL": lon, "LATERAL": ok, "TACTICAL": tac, "STRATEGIC": st}}


def test_to_vdt_families_polarity_indicator_and_not_binding():
    f, nb = C.to_vdt_families(_rep(adverse_acc=True), _P)
    lon = f["LONGITUDINAL"]
    assert lon["fam_ci.a.accuracy"]["worse_if"] == "negative" and lon["fam_ci.e_m"]["worse_if"] == "positive"
    assert lon["fam_ci.speed_bias"]["lo"] == lon["fam_ci.speed_bias"]["hi"] == 1.0 and lon["fam_ci.speed_bias"]["worse_if"] == "positive"     # instrument-adverse indicator
    assert "fam_ci.x_bias" not in lon and any(n["component"] == "fam_ci.x_bias" for n in nb)                                                   # undecidable: not in the guard
    tac = f["TACTICAL"]
    assert tac["selection_quality.regret_x100"]["worse_if"] == "positive" and tac["selection_quality.top1_rate_x100"]["worse_if"] == "negative"
    assert "command_adherence.lateral_offset_bias" not in tac                                                                                  # signed offset: not a paired sign test
    fam = {"VT": f, "VT-r": f}
    r = C.VR.check_families(fam)                                                                                                               # accepted by vdt_read's own checker
    assert r["ok"] is False and "LONGITUDINAL.fam_ci.a.accuracy" in r["separated_worse_VT"] and "LONGITUDINAL.fam_ci.speed_bias" in r["separated_worse_VT"]
    assert "TACTICAL.selection_quality.regret_x100" in r["separated_worse_VT"] and not r["missing"]


def test_to_vdt_families_clean_is_ok_and_empty_family_is_missing():
    f, _ = C.to_vdt_families(_rep(adverse_acc=False, bias_adverse=False), _P)
    f["TACTICAL"].pop("selection_quality.regret_x100")
    f["TACTICAL"]["selection_quality.regret_x100"] = {"point": 0.0, "lo": 0.0, "hi": 0.0, "worse_if": "positive"}
    assert C.VR.check_families({"VT": f, "VT-r": f}) == {"ok": True, "missing": [], "separated_worse_VT": [], "separated_worse_by_arm": {}}
    rep = _rep()
    rep["families"]["TACTICAL"]["present"] = False                                        # instrument says not present (e.g. selection quality NOT COMPUTED)
    g, _ = C.to_vdt_families(rep, _P)
    assert g["TACTICAL"] == {} and C.VR.check_families({"VT": g, "VT-r": g})["ok"] is False and "VT.TACTICAL" in C.VR.check_families({"VT": g, "VT-r": g})["missing"]


def test_build_seams_refusals(tmp_path):
    z = np.load(C.V.NT_PROPOSALS, allow_pickle=False)
    tok, bp = z["token"].astype(str), z["pick"].astype(int)
    np.savez(tmp_path / "p.npz", token=tok[:10], k_ship=bp[:10], VT=bp[:10], VT_r=bp[:10])
    with pytest.raises(SystemExit, match="cover 10 of 12146"):
        C.build_seams(tmp_path / "p.npz", tmp_path / "o")
    np.savez(tmp_path / "q.npz", token=tok, k_ship=bp, VT=np.full(len(tok), 64), VT_r=bp)
    with pytest.raises(SystemExit, match="outside"):
        C.build_seams(tmp_path / "q.npz", tmp_path / "o2")
    np.savez(tmp_path / "r.npz", token=tok, k_ship=bp, VT_r=bp)
    with pytest.raises(SystemExit, match="lacks VT"):
        C.build_seams(tmp_path / "r.npz", tmp_path / "o3")
    np.savez(tmp_path / "s.npz", token=tok, k_ship=bp, VT=bp)
    with pytest.raises(SystemExit, match="neither VT_r nor VT_0"):
        C.build_seams(tmp_path / "s.npz", tmp_path / "o4")
    np.savez(tmp_path / "t.npz", token=tok, k_ship=(bp + 1) % 64, VT=bp, VT_r=bp)
    with pytest.raises(SystemExit, match="k_ship"):
        C.build_seams(tmp_path / "t.npz", tmp_path / "o5")
    np.savez(tmp_path / "u.npz", token=np.array(["nope"] * 3), k_ship=bp[:3], VT=bp[:3], VT_r=bp[:3])
    with pytest.raises(SystemExit, match="not C1 navtest tokens"):
        C.build_seams(tmp_path / "u.npz", tmp_path / "o6", allow_subset=True)


def test_build_seams_second_arm_falls_back_to_vt0(tmp_path):
    z = np.load(C.V.NT_PROPOSALS, allow_pickle=False)
    tok, bp = z["token"].astype(str), z["pick"].astype(int)
    np.savez(tmp_path / "v.npz", token=tok, k_ship=bp, VT=bp, VT_0=(bp + 3) % 64)
    info = C.build_seams(tmp_path / "v.npz", tmp_path / "o")
    assert info["vtr_absent"] and info["arm_labels"] == {"C1pick": "C1", "VT": "VT", "VT0": "VT_0"} and (tmp_path / "o/seams/seam_VT0.npz").exists()


def test_build_seams_poses_are_proposals_at_the_pick(tmp_path):
    z = np.load(C.V.NT_PROPOSALS, allow_pickle=False)
    tok, bp, pr = z["token"].astype(str), z["pick"].astype(int), z["proposals"]
    vt = (bp + 5) % 64
    np.savez(tmp_path / "w.npz", token=tok, k_ship=bp, VT=vt, VT_r=bp)
    info = C.build_seams(tmp_path / "w.npz", tmp_path / "o")
    s = np.load(tmp_path / "o/seams/seam_VT.npz")
    assert info["full_navtest"] and info["n_VT_differs_from_C1"] == len(tok)
    assert np.array_equal(s["poses"], pr[np.arange(len(tok)), vt]) and np.array_equal(s["token"].astype(str), tok)
    assert np.array_equal(np.load(tmp_path / "o/seams/seam_C1pick.npz")["poses"], pr[np.arange(len(tok)), bp])


def test_cmd_names_every_stage_in_order():
    t = C.cmd_text()
    pos = [t.index(x) for x in ("$VR read", "vdt_confirm.py seams", "SMOKE=50 bash", "vdt_confirm.py selq", "vdt_confirm.py confirm", "$VR confirm")]
    assert pos == sorted(pos) and "RUN=F:/vdactrk_run" in t and "$RUN/nt.npz" in t and "hc40_cal.json" in t and "families_for_vdt.json" in t and "harness_vt.csv" in t


# ------------------------------------------------------------------------------------------------ B. banked smoke runs
def _have(d, fam="fam_smoke50"):
    return (d / fam / "fam.DONE").exists() and Path(TIP).exists() and (d / "selq" / "selq_C1pick.npz").exists()


def _check_identity(r, vt, second):
    ct = r["CTRL-T"]
    assert ct["status"] == "PARTIAL" and ct["n_scored_every_arm"] == 50                    # a 50-token smoke is never PASS
    assert all(v["pass_on_compared"] and v["max_abs"] == 0.0 for v in ct["arms"].values())  # harness == table at C1's picks, EXACTLY
    assert ct["regression_control"]["fails_as_required"]
    for blk in (r["families"]["VT"], r["families"]["VTr_or_second_reported"]):   # key "VT" = the guard arm, whatever its chain label
        assert blk["n_deltas"] >= 80 and blk["n_deltas_exactly_zero_with_CI_0_0"] == blk["n_deltas"]       # every delta exactly 0 with CI [0, 0]
        assert blk["all_four_present"] and blk["none_worse_on_binding_components"]
        assert blk["families"]["STRATEGIC"]["present"] and "STALE" in blk["families"]["STRATEGIC"]["fam_ci_strategic_block"]
        sq = blk["families"]["TACTICAL"]["selection_quality"]
        assert sq["status"] == "COMPUTED" and all(v["point"] == 0 and v["ci95"] == [0.0, 0.0] for v in sq["paired_vs_C1pick"].values())
    assert r["families"]["full_population"] is False and r["csv"]["suffix"] == ".PARTIAL" and r["csv"]["complete"] is False
    chk = r["families"]["vdt_check_families_on_output"]
    assert chk["ok"] is True and chk["missing"] == [] and chk["separated_worse_VT"] == []         # accepted by vdt_read.check_families, none worse


needs_vt_id = pytest.mark.skipif(not _have(W / "identity"), reason="VT-labelled identity smoke absent")
needs_vt_perm = pytest.mark.skipif(not _have(W / "perm"), reason="VT-labelled permuted smoke absent")
needs_va_c1 = pytest.mark.skipif(not _have(VW / "c1"), reason="VAGT smoke absent")
needs_va_perm = pytest.mark.skipif(not _have(VW / "perm"), reason="VAGT smoke absent")


@needs_vt_id
def test_identity_arm_vt_labels(tmp_path):
    """VT's picks = C1's picks: CTRL-T matches exactly, every family delta exactly 0.0 with CI [0, 0]; the files vdt_read reads carry the .PARTIAL suffix."""
    r = C.confirm(W / "identity", "fam_smoke50", TIP, tmp_path)
    _check_identity(r, "VT", "VTr")
    assert (tmp_path / "harness_vt.PARTIAL.csv").exists() and not (tmp_path / "harness_vt.csv").exists()
    assert (tmp_path / "families_for_vdt.PARTIAL.json").exists() and not (tmp_path / "families_for_vdt.json").exists()
    fam = json.loads((tmp_path / "families_for_vdt.PARTIAL.json").read_text())
    for a in ("VT", "VT-r"):
        assert set(C.FAMS) <= set(fam[a]) and all(fam[a][f] for f in C.FAMS)
        assert all(e["point"] == 0 and e["lo"] == 0 and e["hi"] == 0 for f in C.FAMS for e in fam[a][f].values())
    # the smoke csv, read by vdt_read's own CTRL-T on the smoke tokens: pass; on all 12,146: missing tokens -> not passed
    ix, _, tab_all, _, _ = C.VR.load_table(C.V.NT_TABLES[0].replace("s0of2", "s*of2"), check_sha=False)
    pk = np.load(W / "identity" / "seams" / "picks.npz")
    rows = list(csv.DictReader(open(tmp_path / "harness_vt.PARTIAL.csv", encoding="utf-8")))
    assert len(rows) == 50
    have = {x["token"] for x in rows}
    sel = [i for i, t in enumerate(pk["token"].astype(str)) if t in have]
    sub = C.VR.ctrl_t_from_csv(tmp_path / "harness_vt.PARTIAL.csv", [str(pk["token"][i]) for i in sel], pk["VT"][sel], ix, tab_all)
    assert sub["pass"] is True and sub["max_abs"] <= 1e-6
    full = C.VR.ctrl_t_from_csv(tmp_path / "harness_vt.PARTIAL.csv", [str(t) for t in pk["token"]], pk["VT"], ix, tab_all)
    assert full["pass"] is False and full["missing_tokens"] == 12146 - 50


@needs_vt_perm
def test_regression_arm_vt_labels(tmp_path):
    """deliberate regression: VT permuted on 50 tokens.  Deltas must MOVE; CTRL-T against the table at the ORIGINAL picks must FAIL."""
    r = C.confirm(W / "perm", "fam_smoke50", TIP, tmp_path)
    vt, vr = r["families"]["VT"], r["families"]["VTr_or_second_reported"]
    assert vt["n_deltas_exactly_zero_with_CI_0_0"] < vt["n_deltas"]                      # the permuted picks moved the family numbers
    assert vr["n_deltas_exactly_zero_with_CI_0_0"] == vr["n_deltas"]                     # VT-r kept C1's picks: still exactly 0
    sqv = vt["families"]["TACTICAL"]["selection_quality"]["paired_vs_C1pick"]
    assert any(v["point"] != 0 for v in sqv.values())
    assert r["CTRL-T"]["arms"]["VT"]["max_abs"] == 0.0                                   # rows recomputed by the harness on the permuted seam equal the table at those picks
    pk = dict(np.load(W / "perm" / "seams" / "picks.npz"))
    rows_id, _ = C.VC.read_pass_rows(str(W / "identity" / "fam_smoke50" / "pass" / "rows_s*.jsonl"))   # harness output of the ORIGINAL picks
    stale = C.ctrl_t(rows_id, pk, C.VC.load_table_rows(), C.arm_map("VT_r"))
    assert stale["status"] == "FAIL" and stale["arms"]["VT"]["max_abs"] > 0.5 and stale["arms"]["C1pick"]["max_abs"] == 0.0
    fam = json.loads((tmp_path / "families_for_vdt.PARTIAL.json").read_text())
    assert any(e["point"] != 0 for f in C.FAMS for e in fam["VT"][f].values()) and all(e["point"] == 0 for f in C.FAMS for e in fam["VT-r"][f].values())


@needs_va_c1
def test_identity_arm_other_label_set_vagt_smoke(tmp_path):
    """the same machinery on the banked VAGT smoke (labels VA / VAr): proves the label parametrisation, independent of the VT-labelled run."""
    r = C.confirm(VW / "c1", "fam_smoke50", TIP, tmp_path, arms=VAGT_ARMS, vt_label="VA")
    _check_identity(r, "VA", "VAr")


@needs_va_perm
def test_regression_arm_other_label_set_vagt_smoke(tmp_path):
    r = C.confirm(VW / "perm", "fam_smoke50", TIP, tmp_path, arms=VAGT_ARMS, vt_label="VA")
    assert r["families"]["VT"]["n_deltas_exactly_zero_with_CI_0_0"] < r["families"]["VT"]["n_deltas"]
    pk = dict(np.load(VW / "perm" / "seams" / "picks.npz"))
    rows_c1, _ = C.VC.read_pass_rows(str(VW / "c1" / "fam_smoke50" / "pass" / "rows_s*.jsonl"))
    assert C.ctrl_t(rows_c1, pk, C.VC.load_table_rows(), VAGT_ARMS)["status"] == "FAIL"


@needs_va_c1
def test_selection_quality_is_blocking_in_the_vdt_format(tmp_path):
    import shutil
    shutil.copytree(VW / "c1" / "fam_smoke50", tmp_path / "w" / "fam_smoke50", ignore=shutil.ignore_patterns("tactical_selq", "plans"))
    shutil.copytree(VW / "c1" / "seams", tmp_path / "w" / "seams")
    P = C.VC._load_p5c(TIP)
    rep = C.VC.families_report(tmp_path / "w" / "fam_smoke50", "VA", P)
    f, _ = C.to_vdt_families(rep, P)
    assert f["TACTICAL"] == {}                                                           # selection quality absent => TACTICAL absent => MISSING in vdt_read
    assert C.VR.check_families({"VT": f, "VT-r": f})["ok"] is False


def test_selq_tables_one_matrix_three_picks(tmp_path):
    import shutil
    if not (W / "perm" / "seams" / "picks.npz").exists():
        pytest.skip("no seams")
    (tmp_path / "seams").mkdir()
    shutil.copy(W / "perm" / "seams" / "picks.npz", tmp_path / "seams" / "picks.npz")
    info = C.build_selq_tables(tmp_path, ARMS)
    a, b = (np.load(tmp_path / "selq" / f"selq_{x}.npz") for x in ("C1pick", "VT"))
    assert np.array_equal(a["pdms"], b["pdms"]) and (a["pick"] != b["pick"]).sum() == 50 and info["n_tokens"] == 12146
