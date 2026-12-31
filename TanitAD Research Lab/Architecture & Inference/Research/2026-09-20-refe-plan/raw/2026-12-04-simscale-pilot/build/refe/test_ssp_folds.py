"""SSPOOL fold rule (card section 2.2), union index (CTRL-UNION), fold map (CTRL-FOLDMAP), leak control (CTRL-LEAK-SS), real-only guard, and the union builder.  Pure CPU / numpy, no torch trainer.
Every control has its deliberate-regression arm and it must turn RED."""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pytest

import safehead_data as D
import ssp_common as S
import ssp_controls as K
import ssp_synth
import ssp_union as U


@pytest.fixture()
def world(tmp_path):
    union, real = ssp_synth.make_union_index(tmp_path / "w")
    return {"union": union, "real": real, "rows": S.read_index(union), "l2": S.read_index(real), "tmp": tmp_path}


def test_expected_fold_is_the_cards_rule(world):
    rows = world["rows"]
    exp = S.expected_fold_of_log(rows)
    real_logs = sorted({r["log"] for r in rows if r["src"] != "simscale"})
    new_logs = sorted({r["log"] for r in rows if r["src"] == "simscale"} - set(real_logs))
    assert len(real_logs) == 10 and len(new_logs) == 4 and len(exp) == 14
    assert all(exp[lg] == D.cv_folds(real_logs, 5)[lg] for lg in real_logs)                  # (1) the real logs keep Level 2's rule over THEMSELVES
    assert all(exp[lg] == D.cv_folds(new_logs, 5)[lg] for lg in new_logs)                    # (3) the new logs: cv_folds over the new logs only
    shared = {r["log"] for r in rows if r["src"] == "simscale"} & set(real_logs)
    assert len(shared) == 3 and all(int(r["fold"]) == exp[r["log"]] for r in rows if r["log"] in shared)     # (2) inherited
    assert S.fold_rule_reasons(rows) == []
    # a real-only index degenerates to Level 2's rule
    assert S.expected_fold_of_log(world["l2"]) == D.cv_folds(sorted({r["log"] for r in world["l2"]}), 5)
    # the literal Level 2 rule over the union moves real logs (the card's 88 of 107, here on the synthetic fixture)
    lit = D.cv_folds(sorted({r["log"] for r in rows}), 5)
    assert sum(lit[lg] != exp[lg] for lg in real_logs) >= 5


def test_fold_rule_regressions_are_red(world):
    rows = world["rows"]
    exp = S.expected_fold_of_log(rows)
    # ss_fold_refold: the union-wide refold
    lit = D.cv_folds(sorted({r["log"] for r in rows}), 5)
    refold = [{**r, "fold": lit[r["log"]]} for r in rows]
    assert any("section 2.2" in x for x in S.fold_rule_reasons(refold))
    # ss_fold_split: one SimScale row of a shared log in another fold
    sh = next(r for r in rows if r["src"] == "simscale" and r["log"] in {x["log"] for x in rows if x["src"] != "simscale"})
    split = [{**r, "fold": (int(r["fold"]) + 1) % 5} if r is sh else r for r in rows]
    reasons = S.fold_rule_reasons(split)
    assert any("more than one fold" in x for x in reasons) and any("section 2.2" in x for x in reasons)
    # a new log not folded by cv_folds over the new logs
    nl = next(r["log"] for r in rows if r["src"] == "simscale" and r["log"] not in {x["log"] for x in rows if x["src"] != "simscale"})
    wrong = [{**r, "fold": (exp[nl] + 1) % 5} if r["log"] == nl else r for r in rows]
    assert S.fold_rule_reasons(wrong)
    # a real log moved (Level 2's sealed fold changed)
    rl = next(r["log"] for r in rows if r["src"] != "simscale")
    moved = [{**r, "fold": (exp[rl] + 1) % 5} if r["log"] == rl else r for r in rows]
    assert S.fold_rule_reasons(moved)
    assert not K.ctrl_foldmap(moved, world["l2"])["pass"]                                      # CTRL-FOLDMAP also reads Level 2's OWN sealed column
    # the trainer's built record: a union-wide refold in fold_of_log / a wrong pair count
    assert S.fold_rule_reasons(rows, built_fold_of_log=lit)
    assert S.fold_rule_reasons(rows, built_fold_of_log=exp, built_pairs=len(exp) + 1)
    assert S.fold_rule_reasons(rows, built_fold_of_log=exp, built_pairs=len(exp)) == []


def test_ctrl_foldmap_green_and_red(world):
    cf = K.ctrl_foldmap(world["rows"], world["l2"])
    assert cf["pass"] and cf["n_logs"] == 14 and cf["n_real_logs"] == 10 and cf["n_shared_logs_inherited"] == 3 and cf["n_new_logs"] == 4
    exp = S.expected_fold_of_log(world["rows"])
    assert K.ctrl_foldmap(world["rows"], world["l2"], {"fold_of_log": exp, "n_log_fold_pairs": 14})["pass"]
    assert not K.ctrl_foldmap(world["rows"], world["l2"], {"fold_of_log": {**exp, next(iter(exp)): 4 if exp[next(iter(exp))] != 4 else 3}, "n_log_fold_pairs": 14})["pass"]


def test_ctrl_union_green_and_every_regression_red(world):
    assert K.ctrl_union(world["union"], world["real"])["pass"]
    # one changed real row (the card's regression arm ss_union_real_row_changed)
    changed = ssp_synth.rewrite_rows(world["union"], world["tmp"] / "chg.csv", lambda r: {**r, "oos": 1 - int(r["oos"])} if r["token"] == world["l2"][5]["token"] else r)
    c = K.ctrl_union(changed, world["real"])
    assert not c["pass"] and any("not byte-identical" in x for x in c["reasons"])
    # a changed sha256 of one real row, a dropped real row
    sha = ssp_synth.rewrite_rows(world["union"], world["tmp"] / "sha.csv", lambda r: {**r, "sha256": "0" * 64} if r["token"] == world["l2"][0]["token"] else r)
    assert not K.ctrl_union(sha, world["real"])["pass"]
    dropped = ssp_synth.rewrite_rows(world["union"], world["tmp"] / "drop.csv", lambda r: None if r["token"] == world["l2"][7]["token"] else r)
    assert not K.ctrl_union(dropped, world["real"])["pass"]
    # a row that is neither real nor simscale
    alien = ssp_synth.rewrite_rows(world["union"], world["tmp"] / "alien.csv", lambda r: {**r, "src": "other"} if r["src"] == "simscale" and r["token"].endswith("1" * 12) and r["token"].startswith("e000") else r)
    assert any("not 'simscale'" in x for x in K.ctrl_union(alien, world["real"])["reasons"])
    # a duplicate token
    dup = world["tmp"] / "dup.csv"
    lines = world["union"].read_bytes().split(b"\n")
    dup.write_bytes(b"\n".join(lines + [lines[-2]]))
    assert any("duplicate" in x for x in K.ctrl_union(dup, world["real"])["reasons"])
    # the real rows reordered inside the file are still the same multiset: byte-identity is per row, the Pool sorts canonically
    shuf = world["tmp"] / "shuf.csv"
    ls = [x for x in world["union"].read_bytes().split(b"\n") if x]
    shuf.write_bytes(b"\n".join([ls[0]] + ls[1:][::-1]) + b"\n")
    assert K.ctrl_union(shuf, world["real"])["pass"]


def test_ctrl_leak_ss(world):
    rows = world["rows"]
    ss_log = next(r["log"] for r in rows if r["src"] == "simscale")
    assert K.ctrl_leak_ss(rows, {"2099.01.01.00.00.00_veh-35_00000_00001"})["pass"]
    assert not K.ctrl_leak_ss(rows, {ss_log})["pass"]                                         # a SimScale base log that is a navtest log
    ss_tok = next(r["token"] for r in rows if r["src"] == "simscale")
    assert not K.ctrl_leak_ss(rows, set(), {ss_tok})["pass"]                                  # a SimScale token that is a navtest token
    clash = [dict(r) for r in rows]
    clash.append({**next(r for r in rows if r["src"] == "simscale"), "src": "x150"})          # the same token as a real-pool row
    assert not K.ctrl_leak_ss(clash, set())["pass"]


def test_real_only_guard_and_oofreal(world):
    assert K.ctrl_real_only(world["l2"])["pass"]
    r = K.ctrl_real_only(world["rows"])
    assert not r["pass"] and r["n_simscale_rows"] == 35
    with pytest.raises(SystemExit, match="SimScale rows only ever TRAIN"):
        S.assert_real_only(world["rows"], "an OOF read")
    S.assert_real_only(world["l2"], "an OOF read")
    sha = S.pool_tokens_sha(world["l2"])
    assert K.ctrl_oofreal({"tokens_sha256": sha, "n": 60}, sha)["pass"]
    assert not K.ctrl_oofreal({"tokens_sha256": S.pool_tokens_sha(world["rows"]), "n": 95}, sha)["pass"]
    one = world["l2"] + [next(r for r in world["rows"] if r["src"] == "simscale")]
    assert not K.ctrl_oofreal({"tokens_sha256": S.pool_tokens_sha(one), "n": 61}, sha)["pass"]      # a single SimScale row in the OOF changes the token sha
    assert S.pool_tokens_sha(list(reversed(world["l2"]))) == sha                                   # the sha is over the canonical (log, token) order, not the file order


def ss_only_index(world, out):
    rows = [r for r in world["rows"] if r["src"] == "simscale"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        cols = ["token", "log", "split", "file", "sha256", "src", "fold", "oos", "frames", "yaw_rate_fd", "scene_token"]           # ss_merge keeps ss_index's extra columns
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "yaw_rate_fd": 0.0, "scene_token": r["token"][:8]})
    return out


def test_union_builder_roundtrip_and_refusals(world):
    ssi = ss_only_index(world, world["tmp"] / "ss_only.csv")
    rep = U.build_union(world["real"], ssi, world["tmp"] / "built", check_files=True)
    assert rep["n_real_rows"] == 60 and rep["n_simscale_rows"] == 35 and rep["n_rows"] == 95 and rep["ctrl_union"]["pass"] and rep["ctrl_foldmap"]["pass"]
    built = world["tmp"] / "built" / "index_ss.csv"
    assert (world["tmp"] / "built" / "index_ss.sha256").read_text().split()[0] == S.sha256_file(built)
    assert S.fold_rule_reasons(S.read_index(built)) == []
    # the built union is a valid trainer pool (Pool loads it unchanged)
    import l2_common as C
    pool = C.Pool(built)
    assert pool.n == 95 and int(sum(r["src"] == "simscale" for r in pool.rows)) == 35
    # refusals: a wrong fold in the SimScale rows, a non-simscale src, a missing part file
    rows = S.read_index(ssi)
    bad_fold = world["tmp"] / "bf.csv"
    with open(bad_fold, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows([{**r, "fold": (int(r["fold"]) + 1) % 5} for r in rows])
    with pytest.raises(SystemExit, match="fails its controls"):
        U.build_union(world["real"], bad_fold, world["tmp"] / "b2")
    bad_src = world["tmp"] / "bs.csv"
    with open(bad_src, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows([{**r, "src": "x150"} for r in rows])
    with pytest.raises(SystemExit, match="not 'simscale'"):
        U.build_union(world["real"], bad_src, world["tmp"] / "b3")
    gone = world["tmp"] / "gone.csv"
    with open(gone, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows([{**r, "file": "/nonexistent/part.npz"} for r in rows])
    with pytest.raises(SystemExit, match="do not exist"):
        U.build_union(world["real"], gone, world["tmp"] / "b4", check_files=True)


if __name__ == "__main__":      # G-SUITE runs this file AS A SCRIPT (ssp_gate.SUITE) and needs rc 0 + the token on stdout
    _rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if _rc == 0:
        print("ZZSSPFOLDS_PASS")
    sys.exit(int(_rc))
