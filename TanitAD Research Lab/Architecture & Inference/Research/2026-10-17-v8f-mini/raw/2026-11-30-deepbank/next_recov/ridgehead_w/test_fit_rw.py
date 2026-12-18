"""tests of fit_rw.py (synthetic records in a temp world; nothing is written into RW/).
run: python -I -X utf8 -m pytest -q test_fit_rw.py --basetemp C:/Users/Admin/deepbank/rw_bt"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_rw as FW  # noqa: E402

D = 24


def make_world(tmp, n_clips=40, signal=True, seed=0, fresh_mode="identity", bad_logged=False, n_bad=0):
    rng = np.random.default_rng(seed)
    w0 = rng.normal(size=D) * 0.3
    c0 = 0.4
    aged_dir = tmp / "aged"
    aged_dir.mkdir()
    ha, ca, ta, ova, dva, lva = [], [], [], [], [], []
    hf, cf, tf, ovf = [], [], [], []
    for c in range(n_clips):
        for t in (35, 39, 43):
            h = rng.normal(size=D) * 2 + 1
            y = (h @ w0 + c0 + rng.normal() * 0.05) if signal else rng.normal()
            ov = 5.0 + rng.normal()
            ha.append(h), ca.append(c), ta.append(t), ova.append(ov), dva.append(-y), lva.append(ov + y)
        for t in (3, 7, 35):
            h = rng.normal(size=D) * 2 + 1
            hf.append(h), cf.append(c), tf.append(t), ovf.append(5.0 + rng.normal())
    n_a = len(ca)
    yf = np.zeros(len(cf))                                   # a fresh start: own == logged
    if signal:
        yf = np.array([h @ w0 + c0 for h in hf])             # (a planted signal on the fresh rows too: the fit is on both)
    np.savez(aged_dir / "BS_s0_h.npz", h_own=np.array(ha, np.float32), ci=np.array(ca), t0=np.array(ta), dv=np.array(dva), own_v=np.array(ova), has=np.ones(n_a))
    lv = np.array(lva) + (0.5 if bad_logged else 0.0)
    np.savez(aged_dir / "BS_s0_code.npz", ci=np.array(ca), t0=np.array(ta), dv=np.array(dva), own_v=np.array(ova), logged_v=lv)
    np.savez(tmp / "fresh.npz", ci=np.array(cf), t0=np.array(tf), dv=-yf, own_v=np.array(ovf), h=np.array(hf, np.float32), dv_hat=np.zeros(len(cf)), n_bad=np.int64(n_bad), mode=np.asarray(fresh_mode))
    sel = tmp / "SEL.json"
    sel.write_text(json.dumps({"clips": [f"train{c}" for c in range(n_clips)]}))
    grids = []
    for i in range(2):
        g = tmp / f"EG{i}.json"
        g.write_text(json.dumps({"order": [f"eval{c}" for c in range(5)]}))
        grids.append(str(g))
    return {"aged_dir": str(aged_dir), "fresh_file": str(tmp / "fresh.npz"), "out_dir": str(tmp / "out"), "fit_rows": str(tmp / "FIT_ROWS.json"), "n_aged": n_a, "n_fresh": len(cf),
            "selection": str(sel), "eval_grids": tuple(grids), "w0": w0, "c0": c0}


def run(wd):
    return FW.fit_seed(0, wd["aged_dir"], wd["fresh_file"], wd["out_dir"], wd["fit_rows"], None, wd["n_aged"], wd["n_fresh"], wd["selection"], wd["eval_grids"])


def test_planted_linear_signal_is_recovered(tmp_path):
    wd = make_world(tmp_path, signal=True)
    js = run(wd)
    z = np.load(wd["out_dir"] + "/readout_s0.npz")
    h = np.random.default_rng(9).normal(size=(200, D)) * 2 + 1
    pred = FW.FIT.predict({k: z[k] for k in ("mu", "sd", "w", "b")}, h)
    want = h @ wd["w0"] + wd["c0"]
    assert np.corrcoef(pred, want)[0, 1] > 0.99 and abs(float(z["b"]) - (wd["c0"] + (np.ones(D) @ wd["w0"]))) < 0.3
    assert js["oof_skill_chosen"] > 0.8 and js["n_rows_by_form"] == {"aged": wd["n_aged"], "fresh": wd["n_fresh"]}


def test_null_gives_skill_near_zero(tmp_path):
    wd = make_world(tmp_path, signal=False)
    js = run(wd)
    assert abs(js["oof_skill_chosen"]) < 0.1 and js["lambda"] >= 100.0                      # nothing to read: heavy shrinkage, skill ~ 0


def test_aged_and_fresh_rows_of_a_clip_always_share_a_fold(tmp_path):
    wd = make_world(tmp_path)
    js = run(wd)
    assert js["C3"]["both_forms_of_a_clip_share_a_fold"] is True
    aged, fresh = FW.FIT.load_rows(wd["aged_dir"], "BS_s0"), FW.load_fresh(wd["fresh_file"])
    rows = FW.stack_rows(aged, fresh)
    fo = FW.fold_of_rows(rows)
    for c in np.unique(rows["ci"]):
        assert len(set(fo[rows["ci"] == c])) == 1
        assert {0, 1} <= set(rows["form"][rows["ci"] == c])                                 # both forms of the clip exist
    # the mutant (folds by ROW) would split a clip across folds: the property is real, not vacuous
    by_row = FW.FIT.fold_ids(np.arange(len(rows["ci"])))
    assert any(len(set(by_row[rows["ci"] == c])) > 1 for c in np.unique(rows["ci"]))


def test_fit_rows_json_is_written_before_the_fit(tmp_path, monkeypatch):
    wd = make_world(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("fit not reached")
    monkeypatch.setattr(FW.FIT, "fit", boom)
    with pytest.raises(RuntimeError):
        run(wd)
    fr = json.load(open(wd["fit_rows"]))
    assert fr["s0"]["aged"]["n"] == wd["n_aged"] and fr["s0"]["fresh"]["n"] == wd["n_fresh"] and len(fr["s0"]["fresh"]["keys"][0]) == 2 and len(fr["s0"]["fresh"]["sha256"]) == 64


def test_target_is_logged_minus_own_and_c3_flags_a_tampered_record(tmp_path):
    t1 = tmp_path / "a"
    t1.mkdir()
    ok = run(make_world(t1))
    assert ok["C3"]["sign_ok"] and ok["C3"]["sign_max_abs_y_minus_logged_minus_own"] <= 1e-5 and ok["C3"]["disjoint"]
    t2 = tmp_path / "b"
    t2.mkdir()
    bad = run(make_world(t2, bad_logged=True))
    assert bad["C3"]["sign_ok"] is False and bad["C3"]["sign_max_abs_y_minus_logged_minus_own"] > 0.4


def test_c3_flags_a_non_identity_fresh_recording_and_an_overlapping_clip_set(tmp_path):
    wd = make_world(tmp_path, fresh_mode="readout")
    assert run(wd)["C3"]["fresh_recording_used_BS_own_head"] is False
    t2 = tmp_path / "c"
    t2.mkdir()
    wd2 = make_world(t2)
    open(wd2["eval_grids"][0], "w").write(json.dumps({"order": ["train3", "eval1"]}))
    js = run(wd2)
    assert js["C3"]["disjoint"] is False and js["C3"]["shared_clip_ids_with_eval"]["eval_grid_0"] == 1


def test_fit_names_no_eval_file_and_reads_none(tmp_path):
    wd = make_world(tmp_path)
    run(wd)
    txt = open(wd["out_dir"] + "/fit_s0.json").read()
    assert not [n for n in FW.EVAL_NAMES if n in txt] and json.loads(txt)["eval_files_read_by_the_fit"] == []
