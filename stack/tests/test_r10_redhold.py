"""refcv10 P7(b)+(c) R10-REDHOLD: the censored HOLD at a red standstill (labels only, no model input). One hop per test, argv -> ... -> the gradient.

What is pinned, and the failure each pin exists for (CLAUDE.md "built, tested, unreachable"):
  * the rule-(c) selector on synthetic rows (every clause), and the builder's count gate (3,437 red-propagated on the real release when it is present, a refusal otherwise);
  * the store: deterministic md5, md5 binding, empty refused;
  * the trainer: argv -> namespace -> pin_args -> attach_dataset -> V3Dataset.__getitem__ (REAL code, a stub v9 join) -> `lon_allowed_v7 == {HOLD}`;
  * the gradient: the patched row gives a NON-ZERO gradient on the HOLD logit through `v9_partial_correction`; an unpatched row (the control) is EXACTLY 0.0;
  * OFF is bit-identical to the tip, and the DEFAULTS are off (checked on the parser, not only the flag);
  * the release's own labels are never overwritten (exact label, existing allowed set, G3-excluded clip);
  * the oversample (rule b): K-1 extra copies, refused when an index-aligned attribute exists;
  * G-DVB + G-LIVE + the eval-loader twin;
  * the deliberate regressions: `scripts/r10_redhold_mutations.py` (the needle tests below are their in-suite twins).
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import build_r10_redhold_labels as BR  # noqa: E402
import launch_gate as LG  # noqa: E402
import refc_v3_train as T  # noqa: E402
from tanitad.data import v9_labels as V9  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402
from tanitad.refs import refcv10_redhold as R  # noqa: E402
from tanitad.train import declared_vs_built as D  # noqa: E402
from tanitad.train import refcv8_train as r8train  # noqa: E402

REAL = Path("E:/refcv8_eval_kit/data/refcv8_v9labels/release_train4572/v9_labels_train.npz")
CLIP_A, CLIP_B = "clip-redhold-a", "clip-redhold-b"


def test_hold_id_is_pinned_to_the_vocabulary():
    assert R.HOLD_V7 == tuple(V9.LON7).index("HOLD") == 5 and R.N_LON7 == len(V9.LON7)


# =========================================================================== #
# the selector + the builder                                                  #
# =========================================================================== #
def _rows(n=8):
    """Row 0 is the one admissible red candidate; every other row breaks exactly one clause."""
    r = {"v_now_ms": np.full(n, 0.0), "lon_v7id": np.full(n, -100, np.int16), "h_obs_s": np.full(n, 5.0), "v_hi_ms": np.full(n, 0.1),
         "reversing": np.zeros(n, np.int8), "red_propagated": np.ones(n, np.int8), "lon_allowed_v7": np.zeros(n, np.uint8), "k": np.arange(n, dtype=np.int16) + 2}
    r["v_now_ms"][1] = 2.0           # moving
    r["lon_v7id"][2] = 7             # labelled
    r["h_obs_s"][3] = 2.9            # < 3 s of future
    r["v_hi_ms"][4] = 0.6            # departs
    r["reversing"][5] = 1
    r["red_propagated"][6] = 0       # not red: D3 excludes it
    r["v_hi_ms"][7] = np.nan         # unknown future
    return r


def test_selector_every_clause_and_d3_red_only():
    m = R.select_rows(_rows())
    assert np.nonzero(m["cand_red"])[0].tolist() == [0]
    assert np.nonzero(m["cand"])[0].tolist() == [0, 6]            # the non-red row 6 is a candidate but NOT patched
    c = R.counts(_rows())
    assert c["ruleC_candidates_all_standstill_unlabelled"] == 2 and c["ruleC_candidates_with_red_propagated"] == 1
    assert c["red_candidates_with_nonempty_allowed_set"] == 0


def _release(tmp_path, n_clips=3, rows_per=8):
    n = n_clips * rows_per
    r = {k: np.concatenate([v] * n_clips) for k, v in _rows(rows_per).items()}
    z = {"row__" + k: v for k, v in r.items()}
    z.update({"clip__sid": np.array([1000 + i for i in range(n_clips)], np.int64), "clip__row0": np.arange(n_clips, dtype=np.int64) * rows_per,
              "clip__n_rows": np.full(n_clips, rows_per, np.int64)})
    p = tmp_path / "rel.npz"
    np.savez(p, **z)
    return str(p), n_clips


def test_builder_gate_builds_on_the_expected_count_and_is_reproducible(tmp_path):
    rel, n = _release(tmp_path)
    a = BR.build(rel, str(tmp_path / "a" / "s.npz"), str(tmp_path / "ca.json"), expect_red=n)
    b = BR.build(rel, str(tmp_path / "b" / "s.npz"), None, expect_red=n)
    assert a["status"] == "BUILT" and a["store_rows"] == n and a["store_md5"] == b["store_md5"] == R.file_md5(tmp_path / "a" / "s.npz")
    st = R.RedHoldStore(tmp_path / "a" / "s.npz", a["store_md5"])
    assert st.has(1000, 2) and st.has(1002, 2) and not st.has(1000, 3) and st.n == n
    assert json.loads((tmp_path / "ca.json").read_text())["status"] == "BUILT"


def test_RED_builder_count_check_refuses_a_different_count_and_builds_nothing(tmp_path):
    rel, n = _release(tmp_path)
    with pytest.raises(SystemExit, match="red-propagated candidates"):
        BR.build(rel, str(tmp_path / "x" / "s.npz"), str(tmp_path / "c.json"), expect_red=n + 1)
    assert not (tmp_path / "x" / "s.npz").exists()
    assert json.loads((tmp_path / "c.json").read_text())["status"] == "COUNT_MISMATCH"        # the difference is REPORTED, not hidden


@pytest.mark.skipif(not REAL.exists(), reason="the v9 train release is not on this machine")
def test_the_real_release_reproduces_3437_and_the_banked_counts(tmp_path):
    z = np.load(REAL, allow_pickle=False)
    rows = {k[5:]: z[k] for k in z.files if k.startswith("row__")}
    c = R.counts(rows)
    assert c["ruleC_candidates_all_standstill_unlabelled"] == 10566 and c["ruleC_candidates_with_red_propagated"] == 3437       # p7_counts.json
    assert c["red_candidates_with_nonempty_allowed_set"] == 0 and c["red_candidates_h_ge_8s"] == 0


# =========================================================================== #
# the store                                                                   #
# =========================================================================== #
def _store(tmp_path, keys, name="s.npz", rel_md5="r" * 32):
    sid, k = [a for a, _ in keys], [b for _, b in keys]
    info = R.write_store(tmp_path / name, sid, k, list(range(len(keys))), {"release_md5": rel_md5, "rule": "t", "builder": "t"})
    return str(tmp_path / name), info["md5"]


def test_store_refuses_a_wrong_md5_a_missing_md5_and_an_empty_set(tmp_path):
    p, md5 = _store(tmp_path, [(1, 2), (1, 3)])
    assert R.RedHoldStore(p, md5).n == 2
    with pytest.raises(SystemExit, match="md5 mismatch"):
        R.RedHoldStore(p, "1" * 32)
    with pytest.raises(SystemExit, match="not set"):
        R.RedHoldStore(p, None)
    with pytest.raises(SystemExit, match="0 rows"):
        R.RedHoldStore(*_store(tmp_path, [], "e.npz"))
    with pytest.raises(SystemExit, match="appears twice"):
        _store(tmp_path, [(1, 2), (1, 2)], "d.npz")


# =========================================================================== #
# argv -> namespace -> pin                                                    #
# =========================================================================== #
def _ns(**kw):
    a = dict(r10_redhold_labels="/x/l.npz", r10_redhold_labels_md5="0" * 32, r10_redhold_oversample=0, tac_decoder_v6=True, w_tac_v6=1.0, refcv8=True, r8_v9_labels="/x/v9.npz")
    a.update(kw)
    return argparse.Namespace(**a)


def test_the_DEFAULT_parses_off_and_the_flags_exist_with_off_defaults():
    a = T.build_parser().parse_args(["--arm", "hier", "--out", "z"])
    assert (a.r10_redhold_labels, a.r10_redhold_labels_md5, a.r10_redhold_oversample) == (None, None, 0)
    R.pin_args(a)
    assert not R.is_on(a)
    b = T.build_parser().parse_args(["--arm", "hier", "--out", "z", "--r10-redhold-labels", "/x/l.npz", "--r10-redhold-labels-md5", "a" * 32, "--r10-redhold-oversample", "3"])
    assert (b.r10_redhold_labels, b.r10_redhold_labels_md5, b.r10_redhold_oversample) == ("/x/l.npz", "a" * 32, 3)


@pytest.mark.parametrize("kw,needle", [
    (dict(r10_redhold_labels=None), "without --r10-redhold-labels"),
    (dict(r10_redhold_labels_md5=None), "mutually required"),
    (dict(r10_redhold_labels_md5="xyz"), "32-hex"),
    (dict(r10_redhold_oversample=1), "not 0"),
    (dict(r10_redhold_oversample=-2), "not 0"),
    (dict(tac_decoder_v6=False), "tac-decoder-v6"),
    (dict(w_tac_v6=0.0), "w-tac-v6"),
    (dict(refcv8=False), "refcv8"),
    (dict(r8_v9_labels=None), "r8-v9-labels"),
])
def test_RED_every_dead_combination_refuses(kw, needle):
    with pytest.raises(SystemExit, match=needle):
        R.pin_args(_ns(**kw))


def test_an_orphan_oversample_refuses_and_the_full_lever_passes():
    with pytest.raises(SystemExit, match="dead flag"):
        R.pin_args(_ns(r10_redhold_labels=None, r10_redhold_labels_md5=None, r10_redhold_oversample=3))
    R.pin_args(_ns())
    R.pin_args(_ns(r10_redhold_oversample=4))


# =========================================================================== #
# the dataset side: REAL V3Dataset.__getitem__, a stub v9 join                #
# =========================================================================== #
IGN = -100


class _StubJoin:
    """What `R8LabelJoin.item` returns for a row the release leaves UNLABELLED on lon: exact class IGNORE, EMPTY allowed set (what the 3,437 rows carry)."""
    lon, lon_al = IGN, [False] * 8

    def item(self, sid, k, now_s, speed_mode=None, cons=False):
        return {"r8_nav_token": torch.tensor(0), "r8_nav_raw": torch.zeros(3), "r8_nav_known": torch.tensor(False), "r8_rc_raw": torch.zeros(2),
                "r8_rc_valid": torch.tensor(False), "v9_lat": torch.tensor(IGN), "v9_lon": torch.tensor(self.lon),
                "v9_lat_allowed": torch.zeros(8, dtype=torch.bool), "v9_lon_allowed": torch.tensor(self.lon_al, dtype=torch.bool),
                "v9_goal_y": torch.zeros(22), "v9_goal_w": torch.ones(22)}


def _ds(join=None):
    cfg = v3.refc_v3_smoke_config(hier=True)
    eps = T._synth_episodes(2, cfg.core, seed=0, clip_ids=[CLIP_A, CLIP_B])
    ds = T.V3Dataset(eps, window=cfg.core.window, max_horizon=20, channels=cfg.core.encoder.in_channels)
    T.restrict_window_starts(ds, "first")
    ds.r8_join, ds.r8_v9_targets, ds.tac_goal_targets = join or _StubJoin(), True, True
    ds._now_s = lambda ep, t: 0.0
    return ds


def _key(ds, i):
    e_i, t = ds.index[i]
    ep = ds.episodes[e_i]
    return int(ep.episode_id), int(t) + int(ds.window) - 1 + int(ds._raw_offset(ep))


def _args_on(path, md5, **kw):
    return argparse.Namespace(**{**dict(r10_redhold_labels=path, r10_redhold_labels_md5=md5, r10_redhold_oversample=0), **kw})


def _patched_ds(tmp_path, which=(0,), **kw):
    ds = _ds()
    p, md5 = _store(tmp_path, [_key(ds, i) for i in which], rel_md5="R" * 32)
    stats = R.attach_dataset(ds, _args_on(p, md5, **kw), "R" * 32)
    return ds, stats, (p, md5)


def test_attach_dataset_and_the_item_carries_exactly_HOLD_on_the_listed_window_only(tmp_path):
    ds, stats, _ = _patched_ds(tmp_path)
    assert stats["n_patched_windows"] == 1 and stats["n_windows"] == 2 and stats["oversample"] == 0
    a, b = ds[0], ds[1]
    assert a["lon_allowed_v7"].tolist() == [False] * 5 + [True] + [False] * 2         # {HOLD}
    assert int(a["lon_v7"]) == IGN                                                    # the exact label stays IGNORE: a partial label, not an exact one
    assert b["lon_allowed_v7"].tolist() == [False] * 8 and int(b["lon_v7"]) == IGN    # the unlisted window is untouched


def test_OFF_is_bit_identical_to_the_tip_and_the_attr_is_unset():
    ds = _ds()
    assert getattr(ds, "_r10_redhold", None) is None
    assert R.attach_dataset(ds, _args_on(None, None), "R" * 32) == {} and getattr(ds, "_r10_redhold", None) is None
    assert ds[0]["lon_allowed_v7"].tolist() == [False] * 8


def test_the_release_labels_are_never_overwritten_and_a_g3_clip_is_masked(tmp_path):
    ds, _, _ = _patched_ds(tmp_path)
    src = ds._r10_redhold
    sid, k = _key(ds, 0)
    exact = torch.zeros(8, dtype=torch.bool)
    exact[7] = True
    assert R.override_lon(src, sid, k, torch.tensor(7), exact).tolist() == exact.tolist()                     # an exact label stays
    part = torch.zeros(8, dtype=torch.bool)
    part[[0, 1]] = True
    assert R.override_lon(src, sid, k, torch.tensor(IGN), part).tolist() == part.tolist()                     # an existing allowed set stays
    assert R.override_lon(src, sid, k, torch.tensor(IGN), torch.zeros(8, dtype=torch.bool), True).tolist() == [False] * 8     # G3-excluded
    assert R.override_lon(src, sid, k + 1, torch.tensor(IGN), torch.zeros(8, dtype=torch.bool)).tolist() == [False] * 8       # another frame


def test_RED_attach_refuses_a_wrong_release_a_wrong_md5_and_a_store_that_hits_no_window(tmp_path):
    ds = _ds()
    p, md5 = _store(tmp_path, [_key(ds, 0)], rel_md5="R" * 32)
    with pytest.raises(SystemExit, match="built against release"):
        R.attach_dataset(ds, _args_on(p, md5), "S" * 32)
    with pytest.raises(SystemExit, match="md5 mismatch"):
        R.attach_dataset(ds, _args_on(p, "1" * 32), "R" * 32)
    p2, m2 = _store(tmp_path, [(7, 7)], "miss.npz", rel_md5="R" * 32)
    with pytest.raises(SystemExit, match="none of the run's"):
        R.attach_dataset(ds, _args_on(p2, m2), "R" * 32)


# ----- rule (b): the oversample -------------------------------------------------------------------------------- #
def test_oversample_appends_K_minus_1_copies_of_the_patched_windows_only_and_off_adds_none(tmp_path):
    ds, stats, _ = _patched_ds(tmp_path, which=(0,), r10_redhold_oversample=4)
    assert stats["n_windows"] == 2 and stats["n_windows_after"] == 5 and len(ds.index) == 5
    assert [_key(ds, i) for i in (0, 2, 3, 4)] == [_key(ds, 0)] * 4 and _key(ds, 1) != _key(ds, 0)
    (tmp_path / "z").mkdir()
    ds0, st0, _ = _patched_ds(tmp_path / "z", which=(0,))
    assert st0["n_windows_after"] == 2 and len(ds0.index) == 2


def test_RED_oversample_refuses_an_index_aligned_attribute(tmp_path):
    ds = _ds()
    ds._some_join = np.zeros(len(ds.index))
    p, md5 = _store(tmp_path, [_key(ds, 0)], rel_md5="R" * 32)
    with pytest.raises(SystemExit, match="index-aligned"):
        R.attach_dataset(ds, _args_on(p, md5, r10_redhold_oversample=3), "R" * 32)


# =========================================================================== #
# the gradient: argv -> target -> `v9_partial_correction` -> the HOLD logit    #
# =========================================================================== #
def _lon_grad(allowed_rows):
    b = len(allowed_rows)
    lon_logits = torch.randn(b, 8, generator=torch.Generator().manual_seed(1)).requires_grad_(True)
    lat_logits = torch.randn(b, 8)
    from tanitad.refs import refcv6_tactical as v6tac
    loss, _ = r8train.v9_partial_correction(lat_logits, lon_logits, torch.full((b,), IGN), torch.full((b,), IGN), torch.zeros(b, 8, dtype=torch.bool),
                                            torch.stack(allowed_rows), v6tac.TacticalLossWeights(), ignore_index=IGN)
    loss.backward()
    return float(loss.detach()), lon_logits.grad.clone()


def test_GREEN_a_patched_row_has_a_nonzero_gradient_on_the_HOLD_logit_and_an_unpatched_control_is_EXACTLY_zero(tmp_path):
    ds, _, _ = _patched_ds(tmp_path)
    batch = torch.utils.data.default_collate([ds[0], ds[1]])
    loss, g = _lon_grad(list(batch["lon_allowed_v7"]))
    assert loss > 0.0
    assert float(g[0].abs().sum()) > 0.0 and float(g[0][R.HOLD_V7]) < 0.0          # -log p(HOLD): pushes the HOLD logit UP
    assert float(g[1].abs().sum()) == 0.0                                          # the unpatched row (the control) reads EXACTLY 0.0
    _, g_off = _lon_grad([torch.zeros(8, dtype=torch.bool)] * 2)
    assert float(g_off.abs().sum()) == 0.0                                         # OFF: no lon supervision at all on these rows


def test_telemetry_counts_only_exact_HOLD_rows_and_is_always_present():
    z = torch.zeros(3, 8, dtype=torch.bool)
    z[0, 5] = True                       # censored HOLD
    z[1, [5, 1]] = True                  # a wider partial set: not counted
    t = R.telemetry(torch.tensor([IGN, IGN, IGN]), z, torch.randn(3, 8))
    assert t["r10_rh_n_hold"] == 1.0 and t["r10_rh_n_lon_sup"] == 2.0 and t["r10_rh_hold_nll"] > 0.0
    t0 = R.telemetry(torch.tensor([IGN]), torch.zeros(1, 8, dtype=torch.bool), torch.randn(1, 8))
    assert t0 == {"r10_rh_n_hold": 0.0, "r10_rh_n_lon_sup": 0.0, "r10_rh_hold_nll": 0.0}


def test_the_trainer_carries_every_hop_in_order():
    src = inspect.getsource(T.train)
    assert "_r10rh_stats = {}" in src and '"r10_redhold_labels": (_r10rh.stamp(model, args)' in src
    i_cen = src.index("_cen8 = r8train.v9_goal_census(")
    i_att = src.index('_r10rh.attach_dataset(ds, args, _j8.manifest["md5"])')
    i_mod = src.index("_r10rh.attach_model(model, args, _r10rh_stats)")
    assert i_cen < i_att < i_mod
    full = inspect.getsource(T)
    for needle in ("_r10rh.add_arguments(g8)", "_r10rh.pin_args(args)", "_r10rh.register_dvb_levers(_dvb.register)",
                   '_r10rh.override_lon(self._r10_redhold, int(ep.episode_id), int(t) + int(w) - 1 + self._raw_offset(ep), item["lon_v7"], item["lon_allowed_v7"], _x8)',
                   '_r10rh.telemetry(batch["lon_v7"]'):
        assert needle in full, needle
    i_o = full.index("_r10rh.override_lon(") ; i_a = full.index('item["lon_allowed_v7"] = _j8["v9_lon_allowed"] & (not _x8)')
    assert i_a < i_o                                                                  # the patch runs AFTER the release's own allowed set is written
    from tanitad.eval import refcv7_loader as LD
    assert "tr._r10rh.attach_model_from_stamp(model, args, config)" in inspect.getsource(LD)


# =========================================================================== #
# G-DVB + the eval twin                                                       #
# =========================================================================== #
def test_GDVB_entries_the_gates_own_coverage_accepts_them_and_the_mismatch_arms():
    assert D.REGISTRY["r10_redhold_labels"].kind == "built" and D.REGISTRY["r10_redhold_oversample"].kind == "built" and D.REGISTRY["r10_redhold_labels_md5"].kind == "elsewhere"
    assert D.coverage(T.build_parser()) == []                                         # the gate refuses a flag with no entry: none is uncovered
    m = argparse.Namespace()
    on = _ns(r10_redhold_labels_md5="a" * 32, r10_redhold_oversample=3)
    assert R.dvb_check(m, on)                                                         # declared, not built
    R.attach_model(m, on, {"md5": "a" * 32, "n_patched_windows": 5, "oversample": 3})
    assert R.dvb_check(m, on) == [] and R.oversample_check(m, on) == []
    off = _ns(r10_redhold_labels=None, r10_redhold_labels_md5=None, r10_redhold_oversample=0)
    assert R.dvb_check(m, off)                                                        # built, not declared
    assert R.dvb_check(m, _ns(r10_redhold_labels_md5="b" * 32, r10_redhold_oversample=3))        # a different file than the build recorded
    assert R.oversample_check(m, _ns(r10_redhold_oversample=2))                       # a different K than the build recorded
    m2 = argparse.Namespace()
    R.attach_model(m2, on, {"md5": "a" * 32, "n_patched_windows": 0, "oversample": 3})
    assert any("n_patched_windows" in str(x) for x in R.dvb_check(m2, on))
    R.attach_model(argparse.Namespace(), off, {"md5": "x", "n_patched_windows": 1, "oversample": 0})   # OFF builds nothing
    assert R.stamp(m, on)["declared"]["md5"] == "a" * 32 and R.stamp(argparse.Namespace(), on) is None


def test_the_eval_loader_twin_reads_the_stamp_and_refuses_a_missing_one():
    m, on = argparse.Namespace(), _ns(r10_redhold_labels_md5="a" * 32, r10_redhold_oversample=3)
    R.attach_model_from_stamp(m, on, {"r10_redhold_labels": {"md5": "a" * 32, "n_patched_windows": 5, "oversample": 3}})
    assert R.dvb_check(m, on) == []
    with pytest.raises(SystemExit, match="no `r10_redhold_labels` stamp"):
        R.attach_model_from_stamp(argparse.Namespace(), on, {})
    R.attach_model_from_stamp(argparse.Namespace(), _ns(r10_redhold_labels=None, r10_redhold_labels_md5=None), {})


# =========================================================================== #
# G-LIVE                                                                      #
# =========================================================================== #
ARGV = ["--r10-redhold-labels", "/x/l.npz", "--r10-redhold-labels-md5", "a" * 32]


def _grows(**kw):
    base = {"r10_rh_n_hold": 2.0, "r10_rh_n_lon_sup": 6.0, "r10_rh_hold_nll": 1.4}
    base.update(kw)
    return [dict(base, step=s) for s in (50, 100)]


def test_GLIVE_inert_without_the_flags_and_accepts_a_live_smoke():
    assert LG.r10redhold_live_reasons(["--steps", "5"], _grows()) == ([], {"on": False})
    r, d = LG.r10redhold_live_reasons(ARGV, _grows())
    assert r == [] and d["n_hold_total"] == 4.0
    assert LG.r10redhold_live_reasons(ARGV + ["--r10-redhold-oversample", "3"], _grows())[0] == []


@pytest.mark.parametrize("rows,argv,needle", [
    ([], ARGV, "no logged row"),
    ([{"step": 50}], ARGV, "missing or non-finite"),
    (_grows(r10_rh_hold_nll=float("nan")), ARGV, "non-finite"),
    (_grows(r10_rh_n_hold=0.0), ARGV, "totals 0"),
    (_grows(r10_rh_hold_nll=0.0), ARGV, "not a live"),
    (_grows(), ARGV[:2], "mutually required"),
    (_grows(), ARGV[2:], "mutually required"),
    (_grows(), ["--r10-redhold-oversample", "3"], "needs"),
])
def test_RED_GLIVE_refuses_a_dead_term(rows, argv, needle):
    reasons, det = LG.r10redhold_live_reasons(argv, rows)
    assert reasons and any(needle in x for x in reasons), reasons
    assert det["on"] is True


def test_the_gate_wires_the_live_check_into_its_reasons():
    src = inspect.getsource(LG)
    assert "rhr, rhd = r10redhold_live_reasons(launch_argv, rows)" in src and "reasons += rhr" in src
