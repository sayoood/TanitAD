"""Tests of pick_trainbank.py: determinism, the held-out must-fail arm, and acceptance by the REAL r8ns loaders (vendored, unedited)."""
import json
import os

import pytest

import export_navtrain_inputs as EXP        # vendored r8ns exporter (real load_sample)
import navtrain_cache_score as CS           # vendored r8ns cache tool (real load_sample, MIN_TOKENS 1000)
import navtrain_common as N
import pick_trainbank as P

HERE = os.path.dirname(os.path.abspath(__file__))


def synth(n_logs=60, per=30, sel=("SEL_A", "SEL_B")):
    """A synthetic pool: ``n_logs`` train logs of ``per`` tokens each (+ the two held-out selection logs, NOT in the pool)."""
    pool_tl, rows, index = {}, [], {}
    for i in range(n_logs):
        ln = f"log{i:03d}"
        for j in range(per):
            t = f"{i:04x}{j:04x}{'ab' * 4}"
            pool_tl[t] = ln
            rows.append({"token": t, "log_name": ln})
            index[t] = {"log": ln, "pos": 3 * j + 7}            # not 0-based, not dense: only the ORDER matters
    pool = {"token_log": pool_tl, "sha256_sorted_tokens": "x", "held_out": {"selection_logs": list(sel)}}
    ss = {"per_log": [{"log": s} for s in sel], "tokens": ["s1", "s2", "s3"]}
    return pool, rows, {"index": index}, ss


def run(tmp, pool, rows, tix, ss, **kw):
    kw.setdefault("n_logs", 40)
    kw.setdefault("per_log", 25)
    kw.setdefault("check_logs", 14)
    return P.run(pool, rows, tix, ss, str(tmp), **kw)


def test_determinism_same_seed_same_sha_and_different_seed_differs(tmp_path):
    pool, rows, tix, ss = synth()
    a = run(tmp_path / "a", pool, rows, tix, ss, seed=0)
    b = run(tmp_path / "b", pool, rows, tix, ss, seed=0)
    c = run(tmp_path / "c", pool, rows, tix, ss, seed=1)
    sha = lambda r: r["files"]["TRAINBANK_TOKENS.json"]["sha256_sorted_tokens"]
    assert sha(a) == sha(b) != sha(c)
    # byte-identical file, not only an equal hash
    assert (tmp_path / "a" / "TRAINBANK_TOKENS.json").read_bytes() == (tmp_path / "b" / "TRAINBANK_TOKENS.json").read_bytes()


def test_evenly_spaced_in_time_and_distinct(tmp_path):
    pool, rows, tix, ss = synth()
    run(tmp_path, pool, rows, tix, ss)
    d = json.load(open(tmp_path / "TRAINBANK_TOKENS.json"))
    pos = {t: v["pos"] for t, v in tix["index"].items()}
    by = {}
    for t, ln in d["token_log"].items():
        by.setdefault(ln, []).append(pos[t])
    assert len(by) == 40 and all(len(v) == 25 for v in by.values())
    for v in by.values():
        v.sort()
        assert v[0] == 7 and v[-1] == 3 * 29 + 7                  # spans the whole log
        gaps = [b - a for a, b in zip(v, v[1:])]
        assert max(gaps) - min(gaps) <= 2 * 3                      # even to within one pool step of rounding


def test_log_stratified_only_logs_with_enough_tokens(tmp_path):
    pool, rows, tix, ss = synth(n_logs=60, per=30)
    # make 25 logs too short (24 tokens): they must never be drawn
    short = {f"log{i:03d}" for i in range(25)}
    for t in [t for t, ln in pool["token_log"].items() if ln in short][:0]:
        pass
    rows2 = [r for r in rows if not (r["log_name"] in short and int(r["token"][4:8], 16) >= 24)]
    run(tmp_path, pool, rows2, tix, ss, n_logs=30)
    d = json.load(open(tmp_path / "TRAINBANK_TOKENS.json"))
    assert not (set(d["log_names"]) & short)
    assert len(d["log_names"]) == 30


def test_skips_tokens_without_a_v2ep_file(tmp_path):
    pool, rows, tix, ss = synth()
    gone = {r["token"] for r in rows[::7]}
    rows2 = [r for r in rows if r["token"] not in gone]
    run(tmp_path, pool, rows2, tix, ss)
    d = json.load(open(tmp_path / "TRAINBANK_TOKENS.json"))
    assert not (set(d["tokens"]) & gone)


def test_heldout_guard_MUST_FAIL_when_a_selection_log_is_picked(tmp_path):
    pool, rows, tix, ss = synth(n_logs=40, per=30)
    # control: nothing wrong -> passes
    run(tmp_path / "ok", pool, rows, tix, ss, n_logs=40)
    # regression arm: put a selection log INTO the pool with full eligibility and draw every log -> it is picked -> must REFUSE
    for j in range(30):
        t = f"ffff{j:04x}cdcdcdcd"
        pool["token_log"][t] = "SEL_A"
        rows.append({"token": t, "log_name": "SEL_A"})
        tix["index"][t] = {"log": "SEL_A", "pos": j}
    with pytest.raises(P.Refused, match="heldout_overlap"):
        run(tmp_path / "bad", pool, rows, tix, ss, n_logs=41)
    assert not os.path.exists(tmp_path / "bad" / "TRAINBANK_TOKENS.json")      # nothing written on a refusal


def test_heldout_guard_MUST_FAIL_on_a_token_overlap_alone():
    with pytest.raises(P.Refused):
        P.assert_heldout_disjoint({"t1": "other"}, {"SEL"}, {"t1"})
    P.assert_heldout_disjoint({"t1": "other"}, {"SEL"}, {"t2"})                  # control


def test_selftest_arm_refuses():
    pool, rows, tix, ss = synth()
    assert P.self_test(pool, ss)["add_one_selection_log"] == "REFUSED"


def test_sha_matches_vendored_navtrain_common():
    toks = ["b", "a", "c" * 16]
    assert P.sha256_tokens(toks) == N.sha256_tokens(toks)


def test_schema_accepted_by_the_real_loaders_unchanged(tmp_path):
    pool, rows, tix, ss = synth(n_logs=60, per=30)
    run(tmp_path, pool, rows, tix, ss, n_logs=40, per_log=25)                  # 1,000 tokens: the real cache tool's MIN_TOKENS floor
    full = str(tmp_path / "TRAINBANK_TOKENS.json")
    s1 = EXP.load_sample(full, "navtrain")
    s2 = CS.load_sample(full, "navtrain")
    assert s1["count"] == s2["count"] == 1000 and s2["_sha256_sorted_tokens"] == s1["sha256_sorted_tokens"]
    assert s1["tokens"] == sorted(s1["tokens"])
    assert set(CS.sample_logs(s2)) == set(s1["log_names"])
    ov, toks = CS.navtrain_split_overrides(full)                                 # the devkit overrides read it too
    assert len(toks) == 1000 and ov[0] == "train_test_split=navtrain"
    # the real loader REFUSES a tampered file (so 'accepted' above is a real check)
    d = json.load(open(full))
    d["tokens"] = d["tokens"][:-1] + ["0" * 16]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(d))
    with pytest.raises(SystemExit):
        EXP.load_sample(str(bad), "navtrain")


def test_check_and_smoke_are_subsets_and_check_is_whole_logs(tmp_path):
    pool, rows, tix, ss = synth()
    run(tmp_path, pool, rows, tix, ss, smoke_logs=4, smoke_per_log=5)
    full = json.load(open(tmp_path / "TRAINBANK_TOKENS.json"))
    chk = json.load(open(tmp_path / "TRAINBANK_CHECK_TOKENS.json"))
    smk = json.load(open(tmp_path / "TRAINBANK_SMOKE_TOKENS.json"))
    assert set(chk["tokens"]) <= set(full["tokens"]) and set(smk["tokens"]) <= set(full["tokens"])
    assert chk["log_names"] == full["log_names"][:14] and smk["log_names"] == full["log_names"][:4]
    for ln in chk["log_names"]:                                                   # all 25 tokens of every check log
        assert sum(1 for v in chk["token_log"].values() if v == ln) == 25
    assert smk["count"] == 20


@pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(HERE), "trainbank", "TRAINBANK_TOKENS.json")), reason="real pick not built")
def test_real_pick_is_what_it_says():
    d = json.load(open(os.path.join(os.path.dirname(HERE), "trainbank", "TRAINBANK_TOKENS.json")))
    assert d["count"] == 5000 and d["n_logs"] == 200 and d["status"] == "FIXED"
    assert d["sha256_sorted_tokens"] == N.sha256_tokens(d["tokens"])
    assert all(a["empty_set"] for a in d["held_out"]["K3_asserts"]) and d["held_out"]["navtest_logs_checked"] is True
    assert not (set(d["log_names"]) & set(d["held_out"]["selection_logs"]))
