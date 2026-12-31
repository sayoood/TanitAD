"""tests of fit_re.py (synthetic every-call records in a temp world; nothing is written into RE/).
run: python -I -X utf8 -m pytest -q test_fit_re.py --basetemp C:/Users/Admin/deepbank/re_bt -p no:cacheprovider"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import fit_re as FE  # noqa: E402

D = 24
T = 3


def write_calls(path, rng, clips, tick0_t0s, w0, c0, signal, mode="identity", n_bad=0, bad_logged=False, drop=None):
    ci, t0, tk, own, lg, h = [], [], [], [], [], []
    for c in clips:
        for t in tick0_t0s:
            for k in range(T):
                if drop == (c, t, k):
                    continue
                hh = rng.normal(size=D) * 2 + 1
                y = (hh @ w0 + c0 + rng.normal() * 0.05) if signal else rng.normal()
                ov = 5.0 + rng.normal()
                ci.append(c), t0.append(t), tk.append(k), own.append(ov), lg.append(ov + y + (0.5 if bad_logged else 0.0)), h.append(hh)
    own, lg = np.array(own), np.array(lg)
    dv = own - (lg - (0.5 if bad_logged else 0.0))                  # the record's own dv (own - logged) as the rollout computed it
    np.savez(path, ci=np.array(ci), t0=np.array(t0), tick=np.array(tk), j=np.array(t0) + 10 * np.array(tk), own_v=own, logged_v=lg, dv=dv, dv_hat=np.zeros(len(ci)), h=np.array(h, np.float32), n_bad=np.int64(n_bad),
             mode=np.asarray(mode), m=np.int64(10), n_ticks=np.int64(T), tick0_max_abs_dv_diff=np.float64(0.0))
    return len(ci)


def make_world(tmp, n_clips=40, signal=True, seed=0, mode="identity", bad_logged=False, n_bad=0, drop=None, with_rw=True):
    rng = np.random.default_rng(seed)
    w0 = rng.normal(size=D) * 0.3
    c0 = 0.4
    clips = list(range(n_clips))
    na = write_calls(tmp / "aged.npz", rng, clips, (35, 39), w0, c0, signal, mode, n_bad, bad_logged, drop)
    nf = write_calls(tmp / "fresh.npz", rng, clips, (3, 7, 35), w0, c0, signal, mode, n_bad, bad_logged)
    sel = tmp / "SEL.json"
    sel.write_text(json.dumps({"clips": [f"train{c}" for c in range(n_clips)]}))
    grids = []
    for i in range(2):
        g = tmp / f"EG{i}.json"
        g.write_text(json.dumps({"order": [f"eval{c}" for c in range(5)]}))
        grids.append(str(g))
    rw = tmp / "RWFR.json"
    if with_rw:
        rw.write_text(json.dumps({"s0": {"aged": {"keys": [[c, t] for c in clips for t in (35, 39)]}, "fresh": {"keys": [[c, t] for c in clips for t in (3, 7, 35)]}}}))
    return {"aged_file": str(tmp / "aged.npz"), "fresh_file": str(tmp / "fresh.npz"), "out_dir": str(tmp / "out"), "fit_rows": str(tmp / "FIT_ROWS.json"), "n_win": (n_clips * 2, n_clips * 3), "selection": str(sel),
            "eval_grids": tuple(grids), "w0": w0, "c0": c0, "rw": str(rw), "n_aged": na, "n_fresh": nf}


def run(wd, lams=None):
    return FE.fit_seed(0, wd["aged_file"], wd["fresh_file"], wd["out_dir"], wd["fit_rows"], wd["n_win"], wd["selection"], wd["eval_grids"], **({"lams": lams} if lams else {}), rw_fit_rows=wd["rw"])


def test_grid_is_nine_lambdas_1e_minus2_to_1e6():
    assert len(FE.LAMBDAS) == 9 and FE.LAMBDAS[0] == 1e-2 and FE.LAMBDAS[-1] == 1e6 and all(abs(np.log10(b / a) - 1) < 1e-9 for a, b in zip(FE.LAMBDAS, FE.LAMBDAS[1:]))
    assert FE.N_AGED == 3813 and FE.N_FRESH == 7197


def test_planted_linear_signal_is_recovered(tmp_path):
    wd = make_world(tmp_path, signal=True)
    js = run(wd)
    z = np.load(wd["out_dir"] + "/readout_s0.npz")
    h = np.random.default_rng(9).normal(size=(200, D)) * 2 + 1
    pred = FE.FIT.predict({k: z[k] for k in ("mu", "sd", "w", "b")}, h)
    want = h @ wd["w0"] + wd["c0"]
    assert np.corrcoef(pred, want)[0, 1] > 0.99
    assert js["oof_skill_chosen"] > 0.8 and js["n_rows_by_form"] == {"aged": wd["n_aged"], "fresh": wd["n_fresh"]} == js["n_rows_expected"]
    assert js["lambda"] in FE.LAMBDAS and len(js["oof_skill_by_lambda"]) == 9 and FE.fit_good(js)


def test_null_gives_skill_near_zero(tmp_path):
    wd = make_world(tmp_path, signal=False)
    js = run(wd)
    assert abs(js["oof_skill_chosen"]) < 0.1 and js["lambda"] >= 100.0                      # nothing to read: heavy shrinkage, skill ~ 0


def test_a_clip_never_splits_across_folds_every_form_every_tick(tmp_path):
    wd = make_world(tmp_path)
    js = run(wd)
    assert js["C3"]["a_clip_is_never_split_across_folds"] is True
    rows = FE.stack_rows(FE.load_calls(wd["aged_file"]), FE.load_calls(wd["fresh_file"]))
    fo = FE.fold_of_rows(rows)
    for c in np.unique(rows["ci"]):
        assert len(set(fo[rows["ci"] == c])) == 1
        assert {0, 1} <= set(rows["form"][rows["ci"] == c]) and {0, 1, 2} <= set(rows["tick"][rows["ci"] == c])
    by_row = FE.FIT.fold_ids(np.arange(len(rows["ci"])))                                  # the mutant (folds by ROW) does split a clip: the property is real
    assert any(len(set(by_row[rows["ci"] == c])) > 1 for c in np.unique(rows["ci"]))
    assert sorted(set(fo)) == [0, 1, 2, 3, 4]


def test_fit_rows_json_is_written_before_the_fit_with_counts_per_form(tmp_path, monkeypatch):
    wd = make_world(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("fit not reached")
    monkeypatch.setattr(FE.FIT, "fit", boom)
    with pytest.raises(RuntimeError):
        run(wd)
    fr = json.load(open(wd["fit_rows"]))["s0"]
    assert fr["aged"]["n"] == wd["n_aged"] and fr["fresh"]["n"] == wd["n_fresh"] and fr["aged"]["n_windows"] == wd["n_win"][0] and fr["fresh"]["n_windows"] == wd["n_win"][1]
    assert len(fr["fresh"]["keys"][0]) == 3 and len(fr["fresh"]["sha256"]) == 64 and fr["n_ticks"] == T


def test_target_is_logged_minus_own_and_c3_flags_a_tampered_record(tmp_path):
    t1 = tmp_path / "a"
    t1.mkdir()
    ok = run(make_world(t1))
    assert ok["C3"]["sign_ok"] and ok["C3"]["sign_max_abs_y_minus_logged_minus_own"] <= 1e-5 and ok["C3"]["sign_vs_recorded_dv"] <= 1e-5 and ok["C3"]["disjoint"]
    t2 = tmp_path / "b"
    t2.mkdir()
    bad = run(make_world(t2, bad_logged=True))                                           # logged_v shifted by 0.5 while the record's own dv (own - logged) says otherwise
    assert bad["C3"]["sign_vs_recorded_dv"] > 0.4 and FE.fit_good(bad) is False
    assert FE.fit_good(ok) is True


def test_c3_flags_a_non_identity_recording_and_an_overlapping_clip_set(tmp_path):
    wd = make_world(tmp_path, mode="readout")
    js = run(wd)
    assert js["C3"]["recordings_used_BS_own_head"] is False and FE.fit_good(js) is False
    t2 = tmp_path / "c"
    t2.mkdir()
    wd2 = make_world(t2)
    open(wd2["eval_grids"][0], "w").write(json.dumps({"order": ["train3", "eval1"]}))
    js2 = run(wd2)
    assert js2["C3"]["disjoint"] is False and js2["C3"]["shared_clip_ids_with_eval"]["eval_grid_0"] == 1 and FE.fit_good(js2) is False
    t3 = tmp_path / "d"
    t3.mkdir()
    js3 = run(make_world(t3, n_bad=2))
    assert js3["C3"]["recordings_used_BS_own_head"] is False


def test_c3_flags_a_window_without_all_its_ticks_and_tick0_keys_that_differ_from_rw(tmp_path):
    wd = make_world(tmp_path, drop=(5, 35, 2))
    js = run(wd)
    assert js["C3"]["every_window_has_a_row"] is False and FE.fit_good(js) is False and js["C3"]["coverage"]["aged"]["windows_with_all_ticks"] == wd["n_win"][0] - 1
    t2 = tmp_path / "e"
    t2.mkdir()
    wd2 = make_world(t2)
    fr = json.load(open(wd2["rw"]))
    fr["s0"]["aged"]["keys"] = fr["s0"]["aged"]["keys"][:-1]
    open(wd2["rw"], "w").write(json.dumps(fr))
    js2 = run(wd2)
    assert js2["C3"]["tick0_keys_equal_RW_fit_rows"] is False and FE.fit_good(js2) is False


def test_fit_names_no_eval_file_and_reads_none(tmp_path):
    wd = make_world(tmp_path)
    run(wd)
    txt = open(wd["out_dir"] + "/fit_s0.json").read()
    assert not [n for n in FE.EVAL_NAMES if n in txt] and json.loads(txt)["eval_files_read_by_the_fit"] == []


def test_lambda_is_chosen_out_of_fold_not_in_sample(tmp_path):
    """pure noise targets and many more features than clips' worth of signal: the in-sample skill at the smallest lambda is high, the out-of-fold skill is not, and the chosen lambda follows the latter"""
    wd = make_world(tmp_path, signal=False, n_clips=12)
    js = run(wd, lams=FE.LAMBDAS)
    oof = np.array(js["oof_skill_by_lambda"])
    assert oof[0] < oof[-1] and js["lambda"] == FE.LAMBDAS[int(np.nanargmax(oof))]
