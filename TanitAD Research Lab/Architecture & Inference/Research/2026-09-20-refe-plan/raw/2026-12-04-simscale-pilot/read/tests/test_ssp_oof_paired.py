"""P1: ssp_oof_paired.py (R8 paired OOF table) on a synthetic pool.  Every refusal has its deliberate-regression arm; the numbers are recomputed independently."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import oof_fixture as F  # noqa: E402
import ssp_oof_paired as P  # noqa: E402
import ssp_read_common as RC  # noqa: E402


@pytest.fixture()
def world(tmp_path):
    idx = F.make_pool(tmp_path / "judge")
    pool = RC.C.Pool(idx)
    ss = F.write_oof(tmp_path / "ss", pool, 1)
    l2p = F.write_oof(tmp_path / "l2p", pool, 2)
    cv_ss = F.write_cv(tmp_path / "cv_ss_s0.json", pool, 500)
    cv_l2p = F.write_cv(tmp_path / "cv_l2p_s0.json", pool, 250)
    cv_ssr = F.write_cv(tmp_path / "cv_ss_red.json", pool, 0)
    cv_l2pr = F.write_cv(tmp_path / "cv_l2p_red.json", pool, 0)
    return dict(tmp=tmp_path, idx=idx, pool=pool, ss=ss, l2p=l2p, cv_ss=cv_ss, cv_l2p=cv_l2p, cv_ssr=cv_ssr, cv_l2pr=cv_l2pr)


def pairs(w):
    return [("s0", w["ss"], "s0", w["cv_ss"], w["l2p"], "s0", w["cv_l2p"]), ("red", w["ss"], "red", w["cv_ssr"], w["l2p"], "red", w["cv_l2pr"])]


def test_numbers_match_independent_recompute(world):
    w = world
    res = P.run(w["idx"], pairs(w), w["tmp"] / "out")
    pool = w["pool"]
    ar = np.arange(pool.n)
    ka = RC.pick_of(np.load(w["ss"] / "oof_s0_step00500.npy"))
    kb = RC.pick_of(np.load(w["l2p"] / "oof_s0_step00250.npy"))
    pd = pool.lab["tr_pdms"].astype(np.float64)
    want = float((pd[ar, ka] - pd[ar, kb]).mean() * 100)
    got = res["pairs"]["s0"]["delta_a_minus_b"]["pdms"]
    assert abs(got["point"] - want) < 1e-9
    assert got["lo"] <= got["point"] <= got["hi"]
    assert res["n_tokens"] == pool.n and res["n_logs"] == 10
    assert (w["tmp"] / "out" / "oof_paired.json").is_file() and (w["tmp"] / "out" / "oof_paired.txt").is_file()
    assert "NEVER DECIDING" in (w["tmp"] / "out" / "oof_paired.txt").read_text(encoding="utf-8")
    assert "outcome" not in json.dumps(res).lower().replace("no outcome", "")        # the table carries no outcome / verdict


def test_step0_both_arms_is_c1_and_delta_zero(world):
    w = world
    res = P.run(w["idx"], [("red", w["ss"], "red", w["cv_ssr"], w["l2p"], "red", w["cv_l2pr"])], w["tmp"] / "o2")
    d = res["pairs"]["red"]["delta_a_minus_b"]["pdms"]
    assert d["point"] == 0.0 and d["lo"] == 0.0 and d["hi"] == 0.0 and res["pairs"]["red"]["n_picks_differ"] == 0


def test_pair_against_itself_is_exactly_zero(world):
    w = world
    res = P.run(w["idx"], [("s0", w["ss"], "s0", w["cv_ss"], w["ss"], "s0", w["cv_ss"])], w["tmp"] / "o3")
    for m, c in res["pairs"]["s0"]["delta_a_minus_b"].items():
        assert c["point"] == 0.0 and c["lo"] == 0.0 and c["hi"] == 0.0, m


def test_strata_and_d_dev_pool(world):
    w = world
    l2 = F.write_oof(w["tmp"] / "l2", w["pool"], 3, arms=("s0",))
    cv_l2 = F.write_cv(w["tmp"] / "cv_l2.json", w["pool"], 0)
    res = P.run(w["idx"], pairs(w)[:1], w["tmp"] / "o4", d_dev=(w["l2p"], "s0", w["cv_l2p"], l2, "s0", cv_l2))
    st = res["pairs"]["s0"]["strata"]
    assert st["in_sample_for_C1 (oos==0)"]["tokens"] + st["oos_for_C1 (oos==1, P7 reserve)"]["tokens"] == w["pool"].n
    assert all("tag" in v for v in st.values())          # the fixture is far below the display-rule size
    pool = w["pool"]
    ar = np.arange(pool.n)
    pd = pool.lab["tr_pdms"].astype(np.float64)
    k2p = RC.pick_of(np.load(w["l2p"] / "oof_s0_step00250.npy"))
    want = abs(float(pd[ar, k2p].mean() * 100) - float(pd[ar, pool.pick].mean() * 100))       # L2 chose step 0 = C1's pick
    assert abs(res["d_dev_pool"]["D_dev_pool"] - want) < 1e-9 and res["d_dev_pool"]["L2_s0_step"] == 0


# ---------------------------------------------------------------- deliberate-regression arms: each must be REFUSED
def refused(w, **kw):
    ss = kw.get("ss", w["ss"])
    with pytest.raises(P.Refused):
        P.run(w["idx"], [("s0", ss, "s0", kw.get("cv_ss", w["cv_ss"]), kw.get("l2p", w["l2p"]), "s0", w["cv_l2p"])], w["tmp"] / "oR")
    assert not (w["tmp"] / "oR" / "oof_paired.json").exists()                          # nothing written on a refusal


def test_RED_row_misaligned_oof_refused(world):
    w = world
    pool = w["pool"]
    perm = np.random.default_rng(9).permutation(pool.n)
    other_sha = RC.sha256_bytes("\n".join(pool.token[perm].tolist()).encode())
    bad = F.write_oof(w["tmp"] / "ss_mis", pool, 1, token_sha=other_sha)               # the OOF was written over a permuted token order
    refused(w, ss=bad)


def test_RED_simscale_contaminated_oof_refused(world):
    w = world
    pool = w["pool"]
    bad = F.write_oof(w["tmp"] / "ss_contam", pool, 1, n=pool.n + 20)                  # 20 SimScale rows rode into the OOF
    refused(w, ss=bad)


def test_RED_simscale_row_in_judge_index_refused(world):
    w = world
    lines = w["idx"].read_text(encoding="utf-8").splitlines()
    head, rows = lines[0], lines[1:]
    cols = head.split(",")
    r = rows[0].split(",")
    r[0], r[cols.index("src")] = "ffff" + "0" * 12, "simscale"
    bad = w["tmp"] / "index_contaminated.csv"
    bad.write_text("\n".join([head] + rows + [",".join(r)]) + "\n", encoding="utf-8")
    with pytest.raises(P.Refused):
        P.run(bad, pairs(w)[:1], w["tmp"] / "oR2")


def test_RED_ss_and_l2p_oof_over_different_tokens_refused(world):
    w = world
    pool = w["pool"]
    other = "f" * 64
    bad = F.write_oof(w["tmp"] / "l2p_other", pool, 2, token_sha=other)
    refused(w, l2p=bad)                                                                # fails its own pool check first; CTRL-OOFREAL is the second line
    # CTRL-OOFREAL alone: both claim the pool's sha but the pair guard compares them
    a = P.load_arm(pool, w["ss"], "s0", w["cv_ss"], "a")
    b = P.load_arm(pool, w["l2p"], "s0", w["cv_l2p"], "b")
    assert a["tokens_sha256"] == b["tokens_sha256"]


def test_RED_wrong_shape_and_nonfinite_refused(world):
    w = world
    refused(w, ss=F.write_oof(w["tmp"] / "ss_shape", w["pool"], 1, bad_shape=True))
    refused(w, ss=F.write_oof(w["tmp"] / "ss_nan", w["pool"], 1, nan=True))


def test_RED_cv_select_of_another_pool_or_ineligible_step_refused(world):
    w = world
    refused(w, cv_ss=F.write_cv(w["tmp"] / "cv_wrong_n.json", w["pool"], 500, n_tokens=w["pool"].n - 1))
    refused(w, cv_ss=F.write_cv(w["tmp"] / "cv_inelig.json", w["pool"], 500, eligible=[250]))


def test_RED_missing_chosen_step_file_refused(world):
    w = world
    (w["ss"] / "oof_s0_step00500.npy").unlink()
    refused(w)


def test_RED_wrong_index_sha_prefix_refused(world):
    w = world
    with pytest.raises(P.Refused):
        P.run(w["idx"], pairs(w)[:1], w["tmp"] / "oR3", expect_prefix="55b07a8e")


def test_cli_returns_2_on_refusal_and_0_on_success(world, capsys):
    w = world
    argv = ["--index", str(w["idx"]), "--pair", "s0", str(w["ss"]), "s0", str(w["cv_ss"]), str(w["l2p"]), "s0", str(w["cv_l2p"]), "--out-dir", str(w["tmp"] / "cli")]
    assert P.main(argv) == 0
    shutil.rmtree(w["ss"] / "..", ignore_errors=False) if False else None
    (w["ss"] / "oof_meta.json").write_text(json.dumps({"n": 1, "tokens_sha256": "x", "arms": ["s0"]}), encoding="utf-8")
    assert P.main(argv) == 2
