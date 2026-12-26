"""Level 2 pool / index / cv5m / repro: synthetic, CPU, tiny."""
import csv
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

import build_index_l2 as BI
import l2_common as C
import l2_cv as CV
import l2_repro as RP
import synth

D = C.D


def _rewrite_index(idx, rows):
    with open(idx, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def test_pool_loads_sorted_and_refuses_a_changed_file(tmp_path):
    idx = synth.make_pool_index(tmp_path, n_logs=6, n_tok=4)
    pool = C.Pool(idx)
    assert pool.n == 24 and list(pool.log) == sorted(pool.log) and pool.props.shape == (24, 64, 20, 3) and pool.label_array().shape == (24, 64, 6)
    assert set(pool.fold.tolist()) <= set(range(5)) and pool.oos.sum() == 8
    f = next(tmp_path.glob("*.npz"))
    z = dict(np.load(f))
    z["tr_ep"] = z["tr_ep"] * 0.5
    np.savez(f, **z)
    with pytest.raises(D.ContractError, match="sha256"):
        C.Pool(idx)


def test_pool_refuses_a_pick_that_is_not_the_planner_rule(tmp_path):
    idx = synth.make_pool_index(tmp_path, n_logs=6, n_tok=4)
    rows = list(csv.DictReader(open(idx)))
    f = Path(rows[0]["file"])
    z = dict(np.load(f))
    z["pick"] = (z["pick"] + 1) % 64
    np.savez(f, **z)
    for r in rows:
        if r["file"] == rows[0]["file"]:
            r["sha256"] = synth.sha(f)
    _rewrite_index(idx, rows)
    with pytest.raises(D.ContractError, match="CTRL-S"):
        C.Pool(idx)


def test_pool_refuses_duplicate_tokens(tmp_path):
    idx = synth.make_pool_index(tmp_path, n_logs=6, n_tok=4)
    rows = list(csv.DictReader(open(idx)))
    rows.append(dict(rows[0]))
    _rewrite_index(idx, rows)
    with pytest.raises(D.ContractError, match="duplicate"):
        C.Pool(idx)


# ---------------------------------------------------------------------------------------------------------------- build_index_l2
def _mk_sources(tmp, *, leak=False, dup_log=False):
    """parent: 3 logs (A in the frame index, B has a local DB, C has neither); x150: 4 logs (frames in the frame index for half the tokens) -> 7 logs total, 6 sealed (folds need >= 5)."""
    cache, par, x150 = tmp / "cache", tmp / "cache" / "out", tmp / "cache" / "x150" / "out"
    par.mkdir(parents=True)
    x150.mkdir(parents=True)
    frames, fr_root, db = tmp / "frames", tmp / "vframes", tmp / "db"
    db.mkdir()
    fi, calib = {}, {}
    rowsP, rowsX = [], []

    def log(i):
        return f"2021.06.{i + 1:02d}.00.00.00_veh-35_{i:05d}_{i + 100:05d}"

    def add(rows, outdir, lg, split, toks, seed):
        p = outdir / f"{lg}.npz"
        synth.make_log_npz(p, lg, toks, split, seed)
        for t in toks:
            rows.append({"token": t, "log": lg, "split": split, "file": f"{lg}.npz", "sha256": synth.sha(p)})
        calib[lg] = {c: [1.0] * 16 for c in C.CAMS}

    def touch(root, lg, imgs):
        for c, im in zip(C.CAMS, imgs):
            (root / lg / c).mkdir(parents=True, exist_ok=True)
            (root / lg / c / f"{im}.jpg").write_bytes(b"x")

    A = log(0)                                                               # parent A: in the frame index, frames in the PARENT dir
    ta = [f"a{j}" + "0" * 14 for j in range(3)]
    add(rowsP, par, A, "train", ta, 1)
    fi[A] = {t: [f"{A}/{c}/img{j}{c}.jpg" for c in C.CAMS] for j, t in enumerate(ta)}
    for j, t in enumerate(ta):
        touch(frames, A, [f"img{j}{c}" for c in C.CAMS])
    B = log(1)                                                               # parent B: NOT in the frame index; the local DB maps tokens -> frames
    tb = [f"b{j}" + "0" * 14 for j in range(3)]
    add(rowsP, par, B, "heldout", tb, 2)
    con = sqlite3.connect(db / f"{B}.db")
    con.execute("CREATE TABLE lidar_pc (token BLOB, timestamp INTEGER)")
    con.execute("CREATE TABLE camera (token BLOB, channel TEXT)")
    con.execute("CREATE TABLE image (camera_token BLOB, timestamp INTEGER, filename_jpg TEXT)")
    for ci, c in enumerate(C.CAMS):
        con.execute("INSERT INTO camera VALUES (?,?)", (bytes([ci + 1]), c))
    for j, t in enumerate(tb):
        con.execute("INSERT INTO lidar_pc VALUES (?,?)", (bytes.fromhex(t), 1_000_000 * j))
        for ci, c in enumerate(C.CAMS):
            con.execute("INSERT INTO image VALUES (?,?,?)", (bytes([ci + 1]), 1_000_000 * j + 10_000, f"sensor_blobs/x/{c}/dbimg{j}{c}.jpg"))
    con.commit()
    con.close()
    for j in range(3):
        touch(frames, B, [f"dbimg{j}{c}" for c in C.CAMS])
    Cl = log(2)                                                              # parent C: nowhere to map -> excluded
    tc = [f"c{j}" + "0" * 14 for j in range(2)]
    add(rowsP, par, Cl, "train", tc, 3)
    for i in range(3, 7):                                                    # x150: first 2 tokens of each log are in the frame index (vdactrk root), the rest are not
        lg = log(i)
        tx = [f"{i:x}{j}" + "0" * 14 for j in range(4)]
        add(rowsX, x150, lg, "train", tx, 10 + i)
        fi[lg] = {t: [f"{lg}/{c}/x{j}{c}.jpg" for c in C.CAMS] for j, t in enumerate(tx[:2])}
        for j in range(2):
            touch(fr_root, lg, [f"x{j}{c}" for c in C.CAMS])
    if dup_log:                                                              # a parent log also listed in x150
        rowsX.append({"token": "zz" + "0" * 14, "log": A, "split": "train", "file": f"{A}.npz", "sha256": rowsP[0]["sha256"]})
    for rows, d in ((rowsP, cache), (rowsX, cache / "x150")):
        _rewrite_index(d / "index.csv", rows)
    json.dump({"logs": fi, "cams": list(C.CAMS)}, open(tmp / "fi.json", "w"))
    json.dump({"logs": calib}, open(tmp / "calib.json", "w"))
    json.dump({"sessions": [{"logs": [{"log": log(3)}]}]}, open(tmp / "reserve.json", "w"))
    (tmp / "ho.txt").write_text(B + "\n")
    nt = tmp / "navtest"
    nt.mkdir()
    nlog = A if leak else "2021.09.09.00.00.00_veh-35_00001_00100"
    np.savez(nt / f"{nlog}.npz", token=np.array(["ff" + "0" * 14]))
    return ["--parent-index", str(cache / "index.csv"), "--x150-index", str(cache / "x150" / "index.csv"), "--parent-frames", str(frames), "--frame-index", str(tmp / "fi.json"),
            "--frame-root", str(fr_root), "--calib-table", str(tmp / "calib.json"), "--reserve-json", str(tmp / "reserve.json"), "--heldout-logs", str(tmp / "ho.txt"),
            "--navtest-dir", str(nt), "--db-root", str(db)]


def test_build_index_counts_exclusions_and_strata(tmp_path):
    src = _mk_sources(tmp_path)
    assert BI.main(src + ["--out", str(tmp_path / "out")]) == 0
    rep = json.load(open(tmp_path / "out" / "index_l2.json"))
    assert rep["sealed_count"] == 3 + 3 + 8 and rep["by_source"]["parent"]["tokens"] == 6 and rep["by_source"]["x150"]["tokens"] == 8
    assert sum(rep["excluded"]["parent"].values()) == 2 and sum(rep["excluded"]["x150"].values()) == 8
    assert rep["ctrl_index"]["every_row_accounted_for"] and rep["ctrl_leak"]["pass"] and rep["oos_stratum"]["tokens"] == 2 and rep["n_logs"] == 6
    assert sum(rep["fold_tokens"].values()) == rep["sealed_count"]
    pool = C.Pool(tmp_path / "out" / "index_l2.csv")
    assert pool.n == 14 and all(len(f) == 4 and f[0].endswith(".jpg") for f in pool.frames)
    assert (tmp_path / "out" / "index_l2.sha256").read_text().split()[0] == rep["index_l2_sha256"] == C.sha256_file(tmp_path / "out" / "index_l2.csv")
    with pytest.raises(SystemExit, match="not empty"):
        BI.main(src + ["--out", str(tmp_path / "out")])


def test_build_index_refuses_leak_and_duplicate_log(tmp_path):
    src = _mk_sources(tmp_path / "a", leak=True)
    with pytest.raises(SystemExit, match="CTRL-LEAK"):
        BI.main(src + ["--out", str(tmp_path / "a" / "out")])
    assert not (tmp_path / "a" / "out" / "index_l2.csv").exists()                      # no sealed index on a leak
    src = _mk_sources(tmp_path / "b", dup_log=True)
    with pytest.raises(SystemExit, match="REFUSED"):
        BI.main(src + ["--out", str(tmp_path / "b" / "out")])


def test_build_index_refuses_a_source_file_changed_after_its_index_row(tmp_path):
    src = _mk_sources(tmp_path)
    f = next((tmp_path / "cache" / "out").glob("*.npz"))
    z = dict(np.load(f))
    z["tr_c"] = 1.0 - z["tr_c"]
    np.savez(f, **z)
    with pytest.raises(SystemExit, match="REFUSED"):
        BI.main(src + ["--out", str(tmp_path / "out")])


# ---------------------------------------------------------------------------------------------------------------- cv5m
def _oracle_oof(pool, noise, seed, bias_to_best=0.0):
    """OOF logits whose agg32 pick is the tracked-PDMS argmax with prob `bias_to_best`, else random."""
    g = np.random.default_rng(seed)
    L = g.normal(0, 3.0, (pool.n, 64, 6)).astype(np.float32) * noise
    if bias_to_best:
        best = pool.lab["tr_pdms"].argmax(1)
        for i in range(pool.n):
            if g.random() < bias_to_best:
                L[i, best[i]] = 12.0
    return L


def test_cv5m_noise_selects_step0_and_the_margin_control(tmp_path):
    pool = C.Pool(synth.make_pool_index(tmp_path, n_logs=30, n_tok=6, oos_logs=5))
    oof = {s: _oracle_oof(pool, 1.0, 100 + s) for s in (250, 500, 1000, 2000)}
    sel = CV.cv_select_from_oof(pool, oof)
    assert sel["chosen_step"] == 0 and sel["eligible_steps"] == [] and sel["ctrl_step0_gain_zero_exactly"]
    assert CV.ctrl_cv(sel, pool)["pass"] and CV.ctrl_red(sel)["pass"]
    m = CV.ctrl_margin(sel["per_log"], [0, 250, 500, 1000, 2000])
    nm = CV.cv_select_from_oof(pool, oof, rule_arm="ds_no_margin")
    assert m["registered_chosen"] == 0 and (m["margin_bites"] == (nm["chosen_step"] != 0))
    assert sel["strata"]["out_of_sample_p7_reserve"]["descriptive_only"]


def test_cv5m_picks_a_real_signal_and_ctrl_cv_catches_tampering(tmp_path):
    pool = C.Pool(synth.make_pool_index(tmp_path, n_logs=30, n_tok=6))
    oof = {250: _oracle_oof(pool, 1.0, 1), 500: _oracle_oof(pool, 1.0, 2, bias_to_best=0.9), 1000: _oracle_oof(pool, 1.0, 3, bias_to_best=0.5)}
    sel = CV.cv_select_from_oof(pool, oof)
    assert sel["chosen_step"] == 500 and 500 in sel["eligible_steps"]
    assert CV.ctrl_cv(sel, pool)["pass"]
    bad = json.loads(json.dumps(sel))
    bad["chosen_step"] = 1000                                                          # tamper: the recorded choice is not what the table says
    assert not CV.ctrl_cv(bad, pool)["pass"]
    bad2 = json.loads(json.dumps(sel))
    bad2["margin_rule"]["margin"] = "point_gain_gt_0"                                  # tamper: a rule that is not the registered one
    assert not CV.ctrl_cv(bad2, pool)["pass"]
    bad3 = json.loads(json.dumps(sel))
    bad3["folds"]["0"] = bad3["folds"]["0"][:-1]                                       # tamper: folds not sorted-name mod 5
    assert not CV.ctrl_cv(bad3, pool)["pass"]


def test_cv5m_guard_blocks_a_step_that_sells_a_subscore(tmp_path):
    """Pick = the proposal with the highest EP among those with NC == 0 whenever one exists: EP and PDMS-by-EP rise, NC falls.  The guard must flag NC and block eligibility."""
    pool = C.Pool(synth.make_pool_index(tmp_path, n_logs=40, n_tok=8))
    ep = pool.lab["tr_ep"].copy()
    nc = pool.lab["tr_nc"]
    L = np.full((pool.n, 64, 6), 0.0, np.float32)
    L[..., 2] = 20.0 * (ep - 0.5) + 30.0 * (nc == 0)                                   # EP-greedy, and it prefers colliding proposals
    L[..., 0] = L[..., 1] = L[..., 3] = L[..., 4] = 8.0
    sel = CV.cv_select_from_oof(pool, {250: L})
    per = sel["margin"]["250"]
    assert "nc" in per["guard_violations"] and not per["eligible"] and sel["chosen_step"] == 0


def test_step0_recomputed_control(tmp_path):
    pool = C.Pool(synth.make_pool_index(tmp_path, n_logs=10, n_tok=4))
    sel = CV.cv_select_from_oof(pool, {250: _oracle_oof(pool, 1.0, 1)}, step0_logits=pool.logits + 0.001)
    assert sel["step0_recomputed"]["pass"]
    sel2 = CV.cv_select_from_oof(pool, {250: _oracle_oof(pool, 1.0, 1)}, step0_logits=pool.logits + 0.5)
    assert not sel2["step0_recomputed"]["pass"]


def test_load_oof_refuses_another_pool(tmp_path):
    pool = C.Pool(synth.make_pool_index(tmp_path, n_logs=6, n_tok=4))
    (tmp_path / "oof").mkdir()
    np.save(tmp_path / "oof" / "oof_s0_step00250.npy", np.zeros((pool.n, 64, 6), np.float32))
    json.dump({"tokens_sha256": "0" * 64, "n": pool.n}, open(tmp_path / "oof" / "oof_meta.json", "w"))
    with pytest.raises(SystemExit, match="different pool"):
        CV.load_oof(tmp_path / "oof", "s0", pool)


# ---------------------------------------------------------------------------------------------------------------- repro metrics
def test_repro_metrics_pass_and_fail(tmp_path):
    pool = C.Pool(synth.make_pool_index(tmp_path, n_logs=10, n_tok=30))
    ok = RP.repro_metrics(pool.logits + 1e-4, pool.logits, pool.pick)
    assert ok["pass"] and ok["argmax_agg32_agreement"] == 1.0
    assert not RP.repro_metrics(pool.logits + 0.05, pool.logits, pool.pick)["pass"]    # median |d| 0.05 > 0.01
    g = np.random.default_rng(0)
    other = RP.repro_metrics(g.normal(0, 1.5, pool.logits.shape).astype(np.float32), pool.logits, pool.pick)   # a different input: argmax agreement collapses
    assert not other["pass"] and other["argmax_agg32_agreement"] < 0.5
    edge = pool.logits.copy()
    for i in range(4):                                                                 # 4 of 300 tokens flip: 98.7 % < 99 %
        edge[i, pool.pick[i]] -= 20.0
    assert not RP.repro_metrics(edge, pool.logits, pool.pick)["pass"]


if __name__ == "__main__":      # G-SUITE runs this file AS A SCRIPT (`python test_l2_data.py --fast`, l2_gate.SUITE) and needs rc 0 + the token on stdout
    _rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if _rc == 0:
        print("ZZL2DATA_PASS")
    sys.exit(int(_rc))
