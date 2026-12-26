"""SimScale route tests (CPU).  Paths that exist only on the dev box skip elsewhere; the torch/cv2 test runs on the pod.

    python -m pytest -q tests/test_ss_route.py            (dev box: C:/Users/Admin/venvs/tanitad/Scripts/python.exe or any python with numpy+pytest)
"""
import csv
import gzip
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROUTE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROUTE))
import ss_common as S  # noqa: E402
import ss_dump as DU  # noqa: E402
import ss_index as SI  # noqa: E402

SAMPLE = ROUTE / "sample2"
TABLE = Path("F:/vdactrk_meta/calib_table_564.json")
X150 = Path("F:/safehead_cache/x150/out")
HC40_DUMP = Path("F:/vdactrk_hc40_c1/hc40_dump.npz")
HC40_LOGS = Path("F:/vdactrk_trk_hc40/navsim_logs/trainval")
YAW = Path("F:/vdactrk_hc40_c1/ego_yaw_hc40.json.gz")
need_sample = pytest.mark.skipif(not (SAMPLE.is_dir() and TABLE.is_file()), reason="sample pkls / calib table not on this machine")


def test_safe_unpickler_refuses_other_classes():
    class Evil:
        def __reduce__(self):
            return (eval, ("1+1",))
    blob = pickle.dumps([Evil()])
    with pytest.raises(pickle.UnpicklingError):
        S.SafeUnpickler(io.BytesIO(blob)).load()
    ok = pickle.dumps([{"a": np.arange(3), "b": (1, 2.0)}])
    assert S.SafeUnpickler(io.BytesIO(ok)).load()[0]["a"].tolist() == [0, 1, 2]


def test_quaternion_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = S.quat_to_rot(q)
        q2 = S.rot_to_quat(R)
        assert np.abs(S.quat_to_rot(q2) - R).max() < 1e-12


@need_sample
def test_index_builds_level2_columns_and_calib_matches_table(tmp_path):
    table = S.load_calib_table(TABLE)
    files = [p.name for p in SAMPLE.glob("*.pkl")]
    rows, gt, sc, rep = SI.build(files, SAMPLE, "/img", table, existing_folds={}, check_img=False, img_prefix="/pod/img")
    assert rep["n_scenes"] == len(files) == 48 and not rep["excluded"]
    assert set(SI.COLS_L2) <= set(rows[0])
    assert rep["n_calib_disagree"] == 0 and rep["calib_vs_table_worst"]["calib_intr_d"] == 0.0 and rep["calib_vs_table_worst"]["calib_trans_d"] == 0.0
    assert rep["calib_vs_table_worst"]["calib_rot_deg"] < 1e-3
    assert all(r["frames"].count("|") == 3 and r["frames"].startswith("/pod/img/") for r in rows)
    assert gt["fut"].shape == (48, 8, 3) and gt["hist"].shape == (48, 3, 3)
    # every fold assigned, by BASE log, one fold per log
    assert {r["fold"] for r in rows} <= set(range(5))
    by = {}
    for r in rows:
        by.setdefault(r["log"], set()).add(r["fold"])
    assert all(len(v) == 1 for v in by.values())
    SI.write_all(tmp_path, rows, gt, sc, rep)
    back = list(csv.DictReader(open(tmp_path / "ss_index.csv", newline="")))
    assert len(back) == 48 and back[0]["src"] == "simscale"


@need_sample
def test_strict_calib_excludes_a_scene_whose_rig_differs():
    table = json.loads(json.dumps(S.load_calib_table(TABLE)))
    f = sorted(p.name for p in SAMPLE.glob("*.pkl"))[0]
    base, _ = S.split_name(f)
    table[base]["CAM_F0"][0] += 5.0                                            # fx moved by 5 px: the deliberate regression
    rows, _, _, rep = SI.build([f], SAMPLE, "/img", table, check_img=False, strict_calib=True)
    assert rep["n_scenes"] == 0 and "scene rig differs from the base log's table row" in rep["excluded"]
    rows, _, _, rep = SI.build([f], SAMPLE, "/img", table, check_img=False, strict_calib=False)
    assert rep["n_scenes"] == 1 and rep["n_calib_disagree"] == 1               # reported, not silent


@need_sample
def test_fold_inheritance_and_oos():
    table = S.load_calib_table(TABLE)
    files = sorted(p.name for p in SAMPLE.glob("*.pkl"))
    base0, _ = S.split_name(files[0])
    rows, _, _, rep = SI.build(files, SAMPLE, "/img", table, existing_folds={base0: 3}, reserve={base0}, check_img=False)
    assert all(r["fold"] == 3 for r in rows if r["log"] == base0)
    assert all(r["oos"] == 1 for r in rows if r["log"] == base0) and rep["folds_inherited_logs"] == 1


@need_sample
def test_missing_jpg_is_an_exclusion(tmp_path):
    table = S.load_calib_table(TABLE)
    f = sorted(p.name for p in SAMPLE.glob("*.pkl"))[0]
    rows, _, _, rep = SI.build([f], SAMPLE, str(tmp_path), table, check_img=True)
    assert rep["n_scenes"] == 0 and rep["excluded"] == {"a current-frame jpg is missing": 1}


@pytest.mark.skipif(not X150.is_dir(), reason="x150 cache not on this machine")
def test_props8_conversion_reproduces_banked_pairs():
    """to_navsim(repair_last_heading(.)) (copied) == the x150 dump's props8 on 300 banked (props, props8) pairs: bit-exact after the same float32 cast."""
    files = sorted(X150.glob("*.npz"))[:10]
    n = worst = 0
    for f in files:
        z = np.load(f, allow_pickle=False)
        for i in range(min(50, len(z["token"]))):
            mine = DU.props8_of(z["props"][i])
            worst = max(worst, float(np.abs(mine - z["props8"][i]).max()))
            n += 1
    assert n >= 300
    assert worst == 0.0, f"props8 differs from the banked dump by {worst}"


def test_props8_deliberate_regression_is_caught():
    p = np.cumsum(np.full((64, 20, 3), 0.1), axis=1).astype(np.float32)
    good = DU.props8_of(p)
    bad = np.stack([DU.to_navsim(p[j]) for j in range(64)]).astype(np.float32)          # WITHOUT the last-heading repair
    assert np.abs(good - bad).max() > 0                                                  # the repair changes the last heading, so dropping it is visible


@pytest.mark.skipif(not (HC40_DUMP.is_file() and HC40_LOGS.is_dir()), reason="HC40 not on this machine")
def test_ego_vec_matches_banked_hc40_ego_on_real_tokens():
    z = np.load(HC40_DUMP, allow_pickle=False)
    tk, lg = [str(t) for t in z["token"]], [str(t) for t in z["log"]]
    log = lg[0]
    o = S.SafeUnpickler(io.BytesIO(open(HC40_LOGS / f"{log}.pkl", "rb").read())).load()
    idx = {x["token"]: j for j, x in enumerate(o)}
    n = 0
    for i in range(len(tk)):
        if lg[i] != log or n >= 40:
            continue
        e = S.ego_status(o[idx[tk[i]]])
        row = {"ego_vx": e["vx"], "ego_vy": e["vy"], "ego_ax": e["ax"], "ego_ay": e["ay"], "yaw_rate_fd": 0.0, "yaw_rate_canbus": 0.0}
        mine = DU.ego_vec(row)
        banked = z["ego"][i]
        assert np.abs(mine[[0, 1, 2, 3, 5, 6]] - banked[[0, 1, 2, 3, 5, 6]]).max() < 1e-6      # slot 4 is the yaw shim, 0 in the banked (pre-shim) `ego`
        assert (DU.onehot_command(o[idx[tk[i]]]["driving_command"]) == z["cmd"][i]).all()
        n += 1
    assert n == 40


@pytest.mark.skipif(not (YAW.is_file() and HC40_LOGS.is_dir()), reason="HC40 yaw table not on this machine")
def test_backward_yaw_rate_tracks_the_banked_table_on_real_logs():
    """The synthetic-scene substitute for angular_rate_z, judged on REAL tokens against the table the model was trained with: reported (corr, rmse), gated at corr >= 0.95."""
    tab = json.load(gzip.open(YAW, "rt"))["table"]
    z = np.load(HC40_DUMP, allow_pickle=False)
    tk, lg = [str(t) for t in z["token"]], [str(t) for t in z["log"]]
    a, b = [], []
    for log in sorted(set(lg))[:4]:
        o = S.SafeUnpickler(io.BytesIO(open(HC40_LOGS / f"{log}.pkl", "rb").read())).load()
        idx = {x["token"]: j for j, x in enumerate(o)}
        for t, l in zip(tk, lg):
            if l != log or t not in tab or idx[t] < 4:
                continue
            j = idx[t]
            a.append(tab[t])
            b.append(S.yaw_rate_backward(o[j - 3:j + 1], cur=3))
    a, b = np.array(a), np.array(b)
    corr = float(np.corrcoef(a, b)[0, 1])
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    print(f"backward yaw rate vs table: n={len(a)} corr={corr:.4f} rmse={rmse:.4f} rad/s (std of table {a.std():.4f})")
    assert corr >= 0.95


def _tiny_dump_setup(tmp_path, monkeypatch):
    """ss_dump.run on a TINY REFe (the real class), real jpg reading, CPU: shapes, pick == agg32 argmax, props8 consistent, resumable parts, and the in-run identity checks pass."""
    torch = pytest.importorskip("torch")
    try:
        import cv2
    except ImportError:
        cv2 = None                                                          # the dev-box venv has no cv2: the frame reader is stubbed there, and exercised for real in the pod smoke
    l2 = ROUTE.parents[1] / "level2" / "build"
    for p in (l2 / "tests", l2):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        import l2_common as C
        from model import REFe, REFeConfig
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Level 2 code not importable here: {e}")
    cfg = REFeConfig(backbone="vitl16", img_h=32, img_w=32, patch=16, width=32, depth=1, heads=2, lora_rank=2, n_registers=2, reg_heads=2, dec_width=32, dec_heads=2, dec_depth=2, nav_mode="command")
    torch.manual_seed(0)
    model = C.freeze_trunk(REFe(cfg))
    if cv2 is None:
        def _fake_load(self, paths):
            return np.stack([np.random.default_rng(abs(hash(p)) % 2**32).random((3, self.h, self.w)).astype(np.float32) for p in paths], 0)
        monkeypatch.setattr(C.FrameLoader, "load", _fake_load)
    monkeypatch.setattr(C, "load_c1", lambda ckpt, sha, device="cpu", test_cfg=None: (model, {"per_sample_calib": True}))
    rig = [[100.0, 100.0, 16.0, 16.0, 0, 0, 0, 0, 0, 1.0, 0.0, 1.5, 1.0, 0.0, 0.0, 0.0]] * 4
    calib = {"fields": list(S.FIELDS), "logs": {"logA": {c: rig[i] for i, c in enumerate(S.CAMS)}}}
    (tmp_path / "calib.json").write_text(json.dumps(calib))
    rows = []
    for k in range(6):
        paths = []
        for c in S.CAMS:
            p = tmp_path / f"{k}_{c}.jpg"
            if cv2 is not None:
                cv2.imwrite(str(p), (np.random.default_rng(k).random((48, 64, 3)) * 255).astype(np.uint8))
            paths.append(str(p).replace("\\", "/"))
        rows.append({"token": f"t{k}", "log": "logA", "frames": "|".join(paths), "ego_vx": 5.0, "ego_vy": 0.1, "ego_ax": 0.2, "ego_ay": 0.0, "yaw_rate_fd": 0.03, "yaw_rate_canbus": 0.0, "cmd": "0100", "scene_token": f"s{k}"})
    with open(tmp_path / "idx.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    argv = ["--index", str(tmp_path / "idx.csv"), "--ckpt", "x", "--ckpt-sha256", "y", "--calib-table", str(tmp_path / "calib.json"), "--out-dir", str(tmp_path / "out"), "--device", "cpu",
            "--batch", "2", "--part-size", "4", "--cert-every", "1", "--threads", "1", "--io-threads", "1"]
    return argv, model, C


def test_dump_tiny_model_end_to_end(tmp_path, monkeypatch):
    argv, model, C = _tiny_dump_setup(tmp_path, monkeypatch)
    assert DU.main(argv) == 0
    parts = sorted((tmp_path / "out").glob("part_*.npz"))
    assert len(parts) == 2
    z = np.load(parts[0], allow_pickle=False)
    n = len(z["token"])
    assert z["props"].shape == (n, 64, 20, 3) and z["props8"].shape == (n, 64, 8, 3) and z["logits"].shape == (n, 64, 6) and z["s"].shape == (n, 64, model.cfg.dec_width)
    assert (C.D.select(z["logits"]) == z["pick"]).all()
    assert np.abs(DU.props8_of(z["props"][0]) - z["props8"][0]).max() == 0
    rep = json.loads((tmp_path / "out" / "dump_report_0of1.json").read_text())
    assert rep["identity"]["fwd_vs_rescore_max"] <= 1e-4 and all(c["pass"] for c in rep["identity"]["cert_checks"]) and rep["identity"]["cert_checks"]
    mt = parts[0].stat().st_mtime_ns
    assert DU.main(argv) == 0 and parts[0].stat().st_mtime_ns == mt           # resumable: existing parts are skipped, not rewritten


def _fake_dump_and_labels(tmp_path, n=6, bad_label_at=None, drop_label_at=None):
    """synthetic dump + label parts for tokens t0..t{n-1} (index rows from the sample pkls)"""
    import ss_merge as M
    rng = np.random.default_rng(3)
    table = S.load_calib_table(TABLE)
    files = sorted(p.name for p in SAMPLE.glob("*.pkl"))[:n]
    rows, gt, sc, rep = SI.build(files, SAMPLE, "/img", table, check_img=False)
    SI.write_all(tmp_path / "idx", rows, gt, sc, rep)
    toks = [r["token"] for r in rows]
    import l2_common as C
    logits = rng.normal(size=(n, 64, 6)).astype(np.float32)
    dump = {"token": np.array(toks), "props": rng.normal(size=(n, 64, 20, 3)).astype(np.float32), "props8": rng.normal(size=(n, 64, 8, 3)).astype(np.float32), "logits": logits,
            "pick": C.D.select(logits).astype(np.int64), "s": rng.normal(size=(n, 64, 8)).astype(np.float32), "ego": np.zeros((n, 7), np.float32), "cmd": np.zeros((n, 4), np.float32)}
    (tmp_path / "dump").mkdir()
    np.savez(tmp_path / "dump" / "part_00000.npz", **dump)
    keep = [i for i in range(n) if i != drop_label_at]
    lab = {"token": np.array([toks[i] for i in keep])}
    for k in M.LAB:
        lab[k] = rng.random((len(keep), 64)).astype(np.float32)
    if bad_label_at is not None:
        lab["tr_ttc"][keep.index(bad_label_at), 3] = np.nan
    (tmp_path / "lab").mkdir()
    np.savez(tmp_path / "lab" / "lab_part_00000.npz", **lab)
    return M, tmp_path / "idx" / "ss_index.csv"


@need_sample
def test_merge_output_loads_in_level2_pool_unchanged(tmp_path):
    l2 = ROUTE.parents[1] / "level2" / "build"
    sys.path.insert(0, str(l2))
    try:
        import l2_common as C
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Level 2 code not importable: {e}")
    M, idx = _fake_dump_and_labels(tmp_path)
    rep = M.merge(str(tmp_path / "dump" / "part_*.npz"), tmp_path / "lab", idx, tmp_path / "merged")
    assert rep["n_merged"] == 6 and rep["excluded"] == {"no dump row": 0, "no label row": 0, "non-finite label": 0, "token not in index": 0}
    pool = C.Pool(tmp_path / "merged" / "index_l2_ss.csv")           # verifies the sha256 and CTRL-S (argmax agg32 == pick)
    assert pool.n == 6 and pool.props.shape == (6, 64, 20, 3) and pool.label_array().shape == (6, 64, 6)
    assert set(pool.rows[0]["src"] for _ in [0]) == {"simscale"}


@need_sample
def test_merge_excludes_missing_and_nonfinite_labels_and_counts_them(tmp_path):
    M, idx = _fake_dump_and_labels(tmp_path, bad_label_at=2, drop_label_at=4)
    rep = M.merge(str(tmp_path / "dump" / "part_*.npz"), tmp_path / "lab", idx, tmp_path / "merged")
    assert rep["n_merged"] == 4 and rep["excluded"]["no label row"] == 1 and rep["excluded"]["non-finite label"] == 1


@need_sample
def test_merge_pool_refuses_a_tampered_out_file(tmp_path):
    l2 = ROUTE.parents[1] / "level2" / "build"
    sys.path.insert(0, str(l2))
    try:
        import l2_common as C
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Level 2 code not importable: {e}")
    M, idx = _fake_dump_and_labels(tmp_path)
    M.merge(str(tmp_path / "dump" / "part_*.npz"), tmp_path / "lab", idx, tmp_path / "merged")
    f = next((tmp_path / "merged" / "out").glob("*.npz"))
    f.write_bytes(f.read_bytes()[:-8] + b"\x00" * 8)
    with pytest.raises(Exception):
        C.Pool(tmp_path / "merged" / "index_l2_ss.csv")


def test_dump_identity_check_goes_red_on_a_deliberate_regression(tmp_path, monkeypatch):
    """the in-run identity (forward logits == score_trajectories on the forward's own context) must STOP the run when the scorer path is perturbed"""
    argv, model, C = _tiny_dump_setup(tmp_path, monkeypatch)
    orig = model.score_trajectories
    monkeypatch.setattr(model, "score_trajectories", lambda trajs, sctx: orig(trajs, sctx) + 0.5)
    assert DU.main(argv) == 3


@need_sample
@pytest.mark.skipif(not HC40_LOGS.is_dir(), reason="HC40 OpenScene logs not on this machine")
def test_base_token_real_rig_equals_synthetic_rig_equals_table_row():
    """On NAVTRAIN tokens present in both sources (the real OpenScene frame at the recovered BASE token and the synthetic scene): the two per-frame rigs and the per-log table row coincide."""
    table = S.load_calib_table(TABLE)
    files = [p.name for p in SAMPLE.glob("*.pkl")]
    rows, _, sc, rep = SI.build(files, SAMPLE, "/img", table, orig_logs_dir=HC40_LOGS, check_img=False)
    cache, n = {}, 0
    for r in rows:
        if not r["base_token"]:
            continue
        lg = r["log"]
        if lg not in cache:
            cache[lg] = {x["token"]: x for x in S.SafeUnpickler(io.BytesIO(open(HC40_LOGS / f"{lg}.pkl", "rb").read())).load()}
        real = S.scene_rig(cache[lg][r["base_token"]])
        syn = np.asarray([sc[r["scene_token"]][c] for c in S.CAMS])
        tab = np.asarray([table[lg][c] for c in S.CAMS])
        for other in (syn, tab):
            d = S.rig_diff(real, other)
            assert d["intr_max_abs"] == 0 and d["trans_max_abs_m"] == 0 and d["rot_max_deg"] < 1e-3
        assert abs(int(cache[lg][r["base_token"]]["timestamp"]) - int(r["ts_cur_us"])) < 5000          # the real frame IS the synthetic current frame's counterpart (<= 5 ms; measured 1.2 ms)
        n += 1
    assert n >= 25
