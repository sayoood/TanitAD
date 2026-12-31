"""R10-RL row-9 knots builder (`stack/scripts/r10rl_row9_knots.py`; LITERALS rows 9 / 15): A1X-C's DEPLOYED PICK knots on the 410 row-9 clips.  RUN AS A WHOLE FILE.

CPU only: the tiny refcv8-type rig (`test_r10rl_probe_fullfan.FanSource`), the SYNTHETIC labeller, synthetic dumps.  Nothing here touches Thor, NAVSIM or the real bridge.

* tiny rig   : the knots file built through `make_base_dump` (the same subprocess path as the base dump, run in-process) equals the deployed pick (`out["traj"]`) of a DIRECT forward
               of the same model, BIT for bit; the 3 clips are not all the fan's first plan (control);
* round trip : the file passes `read_row9` (list by sha256, knots by sha256) and its knots land, unchanged, in the bar slot (the last plan, slot 101 at k = 20) of `plan_layout`
               on a row-9 clip, while a plain clip keeps the human plan;
* refusals   : a count other than the list's, a missing clip, an extra clip, a NaN, a pick that is not the fan's own, a wrong list sha256, a bad commit, a file that exists with other bytes;
* record     : n clips, list / knots sha256, the checkpoint's md5, the commit;
* MUTATIONS  : a COPY of the module source with one statement changed, loaded in-process (the same check must go RED, the control GREEN): the NaN check removed, the list-sha check removed,
               the missing-clip check removed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

STACK = Path(__file__).resolve().parents[1]
SCRIPT = STACK / "scripts" / "r10rl_row9_knots.py"
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_r10rl_probe as TP  # noqa: E402
import test_r10rl_probe_fullfan as FF  # noqa: E402


def _load(src_text=None):
    spec = importlib.util.spec_from_file_location("r10rl_row9_knots_under_test_" + (str(abs(hash(src_text))) if src_text else "orig"), SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    if src_text is None:
        spec.loader.exec_module(mod)
    else:
        exec(compile(src_text, str(SCRIPT), "exec"), mod.__dict__)
    return mod


def mutant(old, new):
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1, (old, src.count(old))
    return _load(src.replace(old, new))


K9 = _load()
TOK3 = ["tok000", "tok001", "tok002"]
COMMIT = "b" * 40


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_list(tmp, toks, name="row9.json") -> Path:
    p = Path(tmp) / name
    p.write_text(json.dumps({"tokens": list(toks)}), encoding="utf-8")
    return p


def in_process_runner():
    """Runs `r10rl_probe.py` on the tiny rig in this process: the command `make_base_dump` builds, parsed and executed (the same fixed arguments)."""
    mod = TP._load_probe()
    cmds = []

    def runner(cmd, env, log_path, timeout_s):
        cmds.append(cmd)
        return int(mod.main(cmd[2:]))

    return runner, cmds


def kit_dir(tmp) -> Path:
    d = Path(tmp) / "probe_code"
    d.mkdir()
    (d / "r10rl_probe.py").write_text("", encoding="utf-8")
    (d / "probe_bridge.json").write_text(json.dumps({"argv": ["--arm", "R8_LEGAL", "--source-factory", "test_r10rl_probe_fullfan:make_source", "--limit", "3"]}), encoding="utf-8")
    return d


def run_tiny(tmp, *, toks=TOK3, list_sha=None, n_expected=3, commit=COMMIT):
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    lst = write_list(tmp, toks)
    ck = tmp / "init.pt"
    ck.write_bytes(b"A1X-C stand-in weights")
    runner, cmds = in_process_runner()
    rec = K9.build(probe_code=str(kit_dir(tmp)), ckpt=str(ck), config="cfg.json", out_knots=tmp / "o" / "row9_knots.json", out_record=tmp / "o" / "rec.json", commit=commit,
                   work_dir=str(tmp / "w"), row9_list=str(lst), row9_list_sha256=list_sha or sha(lst), n_expected=n_expected, label_argv=["--label-backend", "synthetic", "--label-workers", "2"],
                   runner=runner, python=sys.executable, expect_k=None)
    return rec, lst, ck, cmds


# ---------------------------------------------------------------------------------------------------------------- the tiny rig
def test_the_knots_equal_the_deployed_pick_of_a_direct_forward_bit_for_bit(tmp_path):
    rec, _lst, _ck, cmds = run_tiny(tmp_path)
    c = cmds[0]
    assert c[c.index("--mode") + 1] == "sample" and c[c.index("--chains") + 1] == "off" and "--full-fan" in c      # the base dump's own command, not a second inference path
    knots = json.loads((tmp_path / "o" / "row9_knots.json").read_text(encoding="utf-8"))
    assert sorted(knots) == TOK3 and rec["n_clips"] == 3
    src = FF.FanSource(type("A", (), {"limit": 3})())
    firsts = []
    for t in TOK3:
        out, _rec, _res = src.forward(t)
        deployed = out["traj"][0].detach().numpy().astype(np.float32).astype(np.float64)               # the deployed pick: what the model emits
        got = np.asarray(knots[t], np.float64)
        assert got.shape == (8, 2) and np.array_equal(got, deployed), t                               # BIT-identical, through float32 -> JSON -> float64
        fan = out["anchor_traj"][0].detach().numpy().astype(np.float64)
        firsts.append(np.array_equal(got, fan[0]))
    assert not all(firsts)                                                                            # control: the knots are the PICK, not just the fan's first plan


def test_the_record_carries_n_clips_the_checkpoint_md5_the_commit_and_the_hashes(tmp_path):
    rec, lst, ck, _ = run_tiny(tmp_path)
    assert rec["ckpt_md5"] == hashlib.md5(ck.read_bytes()).hexdigest() and rec["code_commit"] == COMMIT and rec["n_clips"] == 3
    assert rec["knots_sha256"] == sha(tmp_path / "o" / "row9_knots.json") and rec["row9_list_sha256"] == sha(lst)
    on_disk = json.loads((tmp_path / "o" / "rec.json").read_text(encoding="utf-8"))
    assert on_disk == rec and on_disk["schema"] == K9.SCHEMA and len(on_disk["bridge_sidecar_sha256"]) == 64 and len(on_disk["dump_npz_sha256"]) == 64


def test_the_file_round_trips_through_read_row9(tmp_path):
    from tanitad.refs import refcv10_rl_train as TR
    rec, lst, _ck, _ = run_tiny(tmp_path)
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"tokens": TOK3 + ["tok003"]}), encoding="utf-8")
    spec = TR.read_pool(pool, sha(pool), n_expected=4)
    r9 = TR.read_row9(lst, tmp_path / "o" / "row9_knots.json", rec["knots_sha256"], spec, list_sha256=sha(lst), n_expected=3)
    assert r9.tokens == frozenset(TOK3) and set(r9.knots) == set(TOK3)
    for t in TOK3:
        assert r9.knots[t].shape == (8, 2) and np.array_equal(r9.knots[t], np.asarray(json.loads((tmp_path / "o" / "row9_knots.json").read_text())[t]))
    with pytest.raises(TR.RlInputError, match="row-9 pick knots"):
        TR.read_row9(lst, tmp_path / "o" / "row9_knots.json", "7" * 64, spec, list_sha256=sha(lst), n_expected=3)       # the knots file is read by its sha256


def test_the_knots_land_in_the_bar_slot_of_plan_layout_on_a_row9_clip(tmp_path):
    """Through the REAL micro-step's proposal: the last plan of a row-9 clip is the file's knots, a plain clip's is its human plan."""
    import test_refcv10_rl_train as RT
    from tanitad.refs import refcv10_rl_train as TR
    rg = RT.Rig()
    plan = np.cumsum(np.abs(np.random.default_rng(4).normal(size=(8, 2))), 0).astype(np.float32)
    cols = {"token": np.asarray(["tokB"]), "pick": np.asarray([2], np.int64), "feat_plan": plan.reshape(1, 16), "fan_end_xy": np.stack([plan[-1]] * 4)[None].astype(np.float32)}
    knots = K9.knots_from_dump(cols, ["tokB"], n_expected=1)
    kp = tmp_path / "k.json"
    kp.write_bytes(K9.knots_bytes(knots))
    lst = write_list(tmp_path, ["tokB"])
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"tokens": RT.TOKENS}), encoding="utf-8")
    spec = TR.read_pool(pool, sha(pool), n_expected=3)
    r9 = TR.read_row9(lst, kp, sha(kp), spec, list_sha256=sha(lst), n_expected=1)
    lab = rg.lab(rg.terms("spread"))
    rg.step(lab, row9=r9, backward=False)
    sent = lab.calls[-1]                                                                              # [B, 22, 8, 2]: what the labeller was asked to score
    bar = RT.N_PLANS - 1
    assert sent.shape[1] == RT.N_PLANS == TR.plan_layout(RT.K, RT.G).n and TR.plan_layout(RT.K, RT.G).blocks[-1][0] == TR.PLAN_NAMES[-1]
    assert np.array_equal(sent[1, bar], plan.astype(np.float64))                                      # tokB is row 9: A1X-C's pick, bit-identical
    assert np.array_equal(sent[0, bar], rg.human["tokA"]) and np.array_equal(sent[2, bar], rg.human["tokC"])     # the others: the human plan a second time


# ---------------------------------------------------------------------------------------------------------------- refusals
def _cols(n=3, k=5, seed=0):
    g = np.random.default_rng(seed)
    fan_end = g.normal(size=(n, k, 2)).astype(np.float32)
    pick = g.integers(0, k, size=n).astype(np.int64)
    plan = g.normal(size=(n, 8, 2)).astype(np.float32)
    plan[:, -1] = fan_end[np.arange(n), pick]
    return {"token": np.asarray([f"t{i}" for i in range(n)]), "pick": pick, "feat_plan": plan.reshape(n, 16), "fan_end_xy": fan_end}


def _refuses(mod, cols, toks, match, **kw):
    with pytest.raises(mod.Row9KnotsRefused, match=match):
        mod.knots_from_dump(cols, toks, **kw)


def test_a_good_dump_reads_and_every_defect_is_refused():
    cols = _cols()
    toks = ["t0", "t1", "t2"]
    k = K9.knots_from_dump(cols, toks, n_expected=3)
    assert set(k) == set(toks) and np.asarray(k["t1"]).shape == (8, 2)
    _refuses(K9, cols, toks, "names 4", n_expected=4)                                                    # a count other than the list's
    _refuses(K9, cols, toks + ["t9"], "missing from the dump", n_expected=4)                            # a missing clip
    _refuses(K9, cols, toks[:2], "not in the row-9 list", n_expected=2)                                  # an extra clip
    nan = _cols()
    nan["feat_plan"][1, 3] = np.nan
    _refuses(K9, nan, toks, "NaN or inf", n_expected=3)
    nan_end = _cols()
    nan_end["fan_end_xy"][0, 0, 0] = np.inf
    _refuses(K9, nan_end, toks, "NaN or inf", n_expected=3)
    wrong = _cols()
    wrong["pick"] = (wrong["pick"] + 1) % 5                                                              # a pick that is not the plan's own
    _refuses(K9, wrong, toks, "deployed pick", n_expected=3)
    oor = _cols()
    oor["pick"][0] = 99
    _refuses(K9, oor, toks, "out of range", n_expected=3)
    lost = {c: v for c, v in _cols().items() if c != "feat_plan"}
    _refuses(K9, lost, toks, "lacks columns", n_expected=3)
    twice = _cols()
    twice["token"][1] = "t0"
    _refuses(K9, twice, toks, "twice", n_expected=3)


def test_build_refuses_a_wrong_list_sha_a_wrong_count_a_bad_commit_and_a_rewrite(tmp_path):
    with pytest.raises(K9.Row9KnotsRefused, match="sha256"):
        run_tiny(tmp_path / "a", list_sha="0" * 64)
    with pytest.raises(K9.Row9KnotsRefused, match="names 4"):
        run_tiny(tmp_path / "b", n_expected=4)
    with pytest.raises(K9.Row9KnotsRefused, match="40 lowercase hex"):
        run_tiny(tmp_path / "c", commit="abc")
    run_tiny(tmp_path / "d")
    d = tmp_path / "d"
    runner, _ = in_process_runner()
    kw = dict(probe_code=str(d / "probe_code"), ckpt=str(d / "init.pt"), config="cfg.json", out_knots=d / "o" / "row9_knots.json", out_record=d / "o" / "rec2.json", commit=COMMIT,
              work_dir=str(d / "w2"), row9_list=str(d / "row9.json"), row9_list_sha256=sha(d / "row9.json"), n_expected=3,
              label_argv=["--label-backend", "synthetic", "--label-workers", "2"], runner=runner, python=sys.executable, expect_k=None)
    K9.build(**kw)                                                                                       # the same bytes again: accepted (idempotent)
    (d / "o" / "row9_knots.json").write_text("{}", encoding="utf-8")
    kw["out_record"], kw["work_dir"] = d / "o" / "rec3.json", str(d / "w3")
    with pytest.raises(K9.Row9KnotsRefused, match="never rewritten"):
        K9.build(**kw)


def test_a_dump_subprocess_that_fails_is_a_refusal_not_a_partial_file(tmp_path):
    lst = write_list(tmp_path, TOK3)
    ck = tmp_path / "init.pt"
    ck.write_bytes(b"x")
    with pytest.raises(K9.Row9KnotsRefused, match="dump of A1X-C's pick failed"):
        K9.build(probe_code=str(kit_dir(tmp_path)), ckpt=str(ck), config="c.json", out_knots=tmp_path / "k.json", out_record=tmp_path / "r.json", commit=COMMIT, work_dir=str(tmp_path / "w"),
                 row9_list=str(lst), row9_list_sha256=sha(lst), n_expected=3, runner=lambda *a: 3, python=sys.executable)
    assert not (tmp_path / "k.json").exists() and not (tmp_path / "r.json").exists()


def test_the_cli_refuses_with_a_marker_and_exit_2(tmp_path, capsys):
    lst = write_list(tmp_path, TOK3)
    ck = tmp_path / "init.pt"
    ck.write_bytes(b"x")
    rc = K9.main(["run", "--probe-code", str(tmp_path), "--ckpt", str(ck), "--config", "c.json", "--row9-list", str(lst), "--out-knots", str(tmp_path / "k.json"),
                  "--out-record", str(tmp_path / "r.json"), "--commit", COMMIT, "--work-dir", str(tmp_path / "w")])
    out = capsys.readouterr().out
    assert rc == 2 and "ZZR10RL_ROW9_KNOTS_REFUSED" in out and "ZZR10RL_ROW9_KNOTS_OK" not in out          # the default pin is the repo literal: this list is not it
    assert "750b01b4" in __import__("tanitad.refs.refcv10_rl_train", fromlist=["x"]).ROW9_LIST_SHA256 and K9.TR.ROW9_N == 410


def test_the_script_is_lf_and_pins_the_repo_constants():
    assert b"\r" not in SCRIPT.read_bytes()
    from tanitad.refs import refcv10_rl_train as TR
    assert K9.TR.ROW9_LIST_SHA256 == TR.ROW9_LIST_SHA256 and K9.TR.ROW9_N == TR.ROW9_N == 410


# ---------------------------------------------------------------------------------------------------------------- MUTATIONS
def _named_refusal(mod, fn, match) -> bool:
    """True iff ``fn`` raises the module's own refusal naming ``match``.  Any other outcome (no raise, a KeyError, another message) is False = the check is gone."""
    try:
        fn()
    except mod.Row9KnotsRefused as ex:
        return re.search(match, str(ex)) is not None
    except Exception:  # noqa: BLE001
        return False
    return False


def test_MUTATION_a_builder_without_the_nan_check_is_caught():
    nan = _cols()
    nan["feat_plan"][1, 3] = np.nan
    toks = ["t0", "t1", "t2"]
    assert _named_refusal(K9, lambda: K9.knots_from_dump(nan, toks, n_expected=3), "NaN or inf")                  # control: GREEN
    bad = mutant("if not np.isfinite(plan.astype(np.float64)).all() or not np.isfinite(end.astype(np.float64)).all():", "if False:")
    assert not _named_refusal(bad, lambda: bad.knots_from_dump(nan, toks, n_expected=3), "NaN or inf")           # RED: the mutant lets a NaN knot through


def test_MUTATION_a_builder_without_the_list_sha_check_is_caught(tmp_path):
    lst = write_list(tmp_path, TOK3)
    assert _named_refusal(K9, lambda: K9.read_list(lst, "0" * 64, 3), "sha256")                                  # control: GREEN
    bad = mutant('IP._check_sha(path, sha256, "row-9 list", Row9KnotsRefused)', "pass")
    assert not _named_refusal(bad, lambda: bad.read_list(lst, "0" * 64, 3), "sha256")                            # RED


def test_MUTATION_a_builder_without_the_missing_clip_check_is_caught():
    cols = _cols()
    toks = ["t0", "t1", "t2", "t9"]
    assert _named_refusal(K9, lambda: K9.knots_from_dump(cols, toks, n_expected=4), "missing from the dump")      # control: GREEN
    bad = mutant("    if lost:\n        raise Row9KnotsRefused(", "    if False:\n        raise Row9KnotsRefused(")
    assert not _named_refusal(bad, lambda: bad.knots_from_dump(cols, toks, n_expected=4), "missing from the dump")   # RED: a KeyError at best, never the named refusal
