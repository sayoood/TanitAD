"""ssp_stage_pod.py + ssp_judge_align.py (MM 2026-12-06, AMENDMENT_1_SSPOOL).  Synthetic pools; every control has a deliberate-regression arm that must go RED."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_common as C  # noqa: E402
import ssp_judge_align as J  # noqa: E402
import ssp_stage_pod as SP  # noqa: E402

COLS = SP.COLS


def _npz(path, tokens, rng, label_shift=0.0):
    n = len(tokens)
    logits = rng.random((n, 64, 6), dtype=np.float32)
    z = {"token": np.array(tokens), "props": rng.random((n, 64, 20, 3), dtype=np.float32), "logits": logits, "pick": C.D.select(logits).astype(np.int64),
         "s": rng.random((n, 64, 8), dtype=np.float32)}
    for k in C.ROW_LABELS + ("tr_pdms",):
        z[k] = (rng.random((n, 64), dtype=np.float32) + np.float32(label_shift)).astype(np.float32)
    np.savez(path, **z)
    return z


def _write(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLS)
        for r in rows:
            w.writerow([r[c] for c in COLS])


def _pools(tmp):
    rng = np.random.default_rng(0)
    db, md, ss = tmp / "db", tmp / "md", tmp / "ssd"
    for d in (db, md, ss):
        d.mkdir()
    rows_db, rows_md, rows_ss = [], [], []
    for li, log in enumerate(["2021.01.01.00.00.00_veh-1_00001_00010", "2021.01.02.00.00.00_veh-2_00001_00010"]):
        toks = [f"{li:02d}{j:014x}" for j in range(5)]
        f_db, f_md = db / f"{log}.npz", md / f"{log}.npz"
        z = _npz(f_db, toks, rng)
        zm = dict(z)
        for k in C.ROW_LABELS + ("tr_pdms",):
            zm[k] = (z[k] * np.float32(0.5)).astype(np.float32)          # the "metadata route" labels differ; nothing else does
        np.savez(f_md, **zm)
        for j, t in enumerate(toks):
            fr = "|".join(f"F:/safehead_cache/frames/{log}/{cam}/{t}{cam}.jpg" for cam in ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0"))
            base = {"token": t, "log": log, "split": "train", "src": "parent", "fold": str(li), "oos": "0", "frames": fr}
            rows_db.append(dict(base, file=str(f_db), sha256=C.sha256_file(f_db)))
            rows_md.append(dict(base, file=str(f_md), sha256=C.sha256_file(f_md)))
        stoks = [f"{t}-000" for t in toks[:3]]
        f_ss = ss / f"ss_part_{li:03d}.npz"
        _npz(f_ss, stoks, rng)
        for t in stoks:
            fr = "|".join(f"/workspace/refe/simscale/img/{t}/{cam}.jpg" for cam in ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0"))
            rows_ss.append({"token": t, "log": log, "split": "train", "src": "simscale", "fold": str(li), "oos": "0", "frames": fr, "file": str(f_ss), "sha256": C.sha256_file(f_ss)})
    _write(rows_db, tmp / "index_l2.csv")
    _write(rows_md, tmp / "index_l2md.csv")
    _write(rows_md + sorted(rows_ss, key=lambda r: (r["log"], r["token"])), tmp / "index_ss.csv")
    return tmp / "index_l2.csv", tmp / "index_l2md.csv", tmp / "index_ss.csv"


def test_stage_pass_and_layout(tmp_path):
    l2, md, un = _pools(tmp_path)
    rep = SP.stage(l2, md, un, tmp_path / "out")
    assert rep["pass"], rep
    assert rep["n_real"] == 10 and rep["n_simscale"] == 6
    pr = SP.S.read_index(tmp_path / "out" / "index_l2p_pod.csv")
    assert {r["file"] for r in pr} == {"/workspace/refe/ssp/labels7760md.npz"}
    assert all(f.startswith("/workspace/refe/frames/") for r in pr for f in r["frames"].split("|"))
    jr = SP.S.read_index(tmp_path / "out" / "index_judge_pod.csv")
    assert {r["sha256"] for r in jr} == {SP.JUDGE_TABLE_SHA} and {r["file"] for r in jr} == {"/workspace/refe/labels/labels7760.npz"}
    assert [r["frames"] for r in jr] == [r["frames"] for r in pr]
    su = SP.S.read_index(tmp_path / "out" / "index_ss_pod.csv")
    assert sum(SP.S.is_ss(r) for r in su) == 6
    assert all(r["frames"].startswith("/workspace/refe/simscale/img/") for r in su if SP.S.is_ss(r))


def test_stage_content_red_on_perturbed_table(tmp_path):
    l2, md, un = _pools(tmp_path)
    rep = SP.stage(l2, md, un, tmp_path / "out", regress="perturb_table")
    assert not rep["ctrl_stage_content"]["pass"] and not rep["pass"]
    assert "logits" in rep["ctrl_stage_content"]["simscale"]["differ"]


def test_stage_refuses_union_on_other_real_index(tmp_path):
    l2, md, un = _pools(tmp_path)
    rows = SP.S.read_index(un)
    rows[0]["fold"] = "4"                                              # the union's real rows are no longer index_l2md's
    _write(rows, tmp_path / "bad_union.csv")
    with pytest.raises(SystemExit, match="not index_l2md"):
        SP.stage(l2, md, tmp_path / "bad_union.csv", tmp_path / "out")


def _judge_pair(tmp):
    l2, md, un = _pools(tmp)
    SP.stage(l2, md, un, tmp / "out")
    return tmp / "out" / "index_judge_pod.csv", tmp / "out" / "index_l2p_pod.csv"


def test_judge_align_pass(tmp_path):
    j, t = _judge_pair(tmp_path)
    assert J.judge_align(j, t, hash_files=False)["pass"]


def test_judge_align_red_when_judge_is_train(tmp_path):
    j, t = _judge_pair(tmp_path)
    r = J.judge_align(t, t, hash_files=False)
    assert not r["pass"] and any("DB-route table" in x for x in r["fails"])


def test_judge_align_red_on_row_order_and_fold(tmp_path):
    j, t = _judge_pair(tmp_path)
    rows = SP.S.read_index(j)
    rows[0], rows[1] = rows[1], rows[0]
    _write(rows, tmp_path / "swap.csv")
    assert not J.judge_align(tmp_path / "swap.csv", t, hash_files=False)["pass"]
    rows = SP.S.read_index(j)
    rows[3]["fold"] = "2"
    _write(rows, tmp_path / "fold.csv")
    r = J.judge_align(tmp_path / "fold.csv", t, hash_files=False)
    assert not r["pass"] and any("column fold" in x for x in r["fails"])


def test_judge_align_red_on_missing_or_wrong_table(tmp_path):
    j, t = _judge_pair(tmp_path)
    r = J.judge_align(j, t, hash_files=True)                           # /workspace/refe/labels/labels7760.npz does not exist here
    assert not r["pass"] and any("does not exist" in x for x in r["fails"])
