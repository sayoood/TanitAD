"""refcv10 P7(d) R10-LIGHT: the TL_RED red-light LABELS on the NAVSIM line (labels only, no model input). One hop per test, argv -> ... -> the gradient.

What is pinned, and the failure each pin exists for (CLAUDE.md "built, tested, unreachable"):
  * the builder: n_pos on the capscorecard fixture, a reproducible md5, `_light_slice` hooked on a synthetic view, the refusals;
  * the store: md5 binding, n_pos == 0 refused;
  * the trainer: argv -> namespace -> pin_args -> attach_dataset -> V3Dataset.__getitem__ (REAL code, a stub v9 join) -> `tac_goal_y/w[17]`;
  * THE DEAD-OVERRIDE TRAP: the class mask is derived from the release census, and the NAVSIM release has TL_RED pos 0, so an override that does not reach the CENSUS
    trains nothing -- shown unpatched (mask 0) and patched (mask 1), and the call ORDER in the trainer is pinned;
  * the gradient: a positive batch gives a NON-ZERO gradient on the TL_RED query weights through the TL_RED goal BCE; a w = 0 control gives EXACTLY 0.0;
  * OFF is bit-identical to the tip;
  * G-DVB + G-LIVE: accepted for a good run, refused for a masked-off head / a dead telemetry / an orphan flag;
  * the deliberate regressions live in `p7d_work/package/logs/mutation_*.log` (run by `tools/run_r10_light_mutations.py`); the needle tests below are their in-suite twins.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import gzip
import hashlib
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
import build_r10_light_labels as BL  # noqa: E402
import launch_gate as LG  # noqa: E402
import refc_v3_train as T  # noqa: E402
from tanitad.data import v9_labels as V9  # noqa: E402
from tanitad.data.v2_dataset import stable_episode_id  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402
from tanitad.refs import refcv6_tactical as v6tac  # noqa: E402
from tanitad.refs import refcv10_light as R  # noqa: E402
from tanitad.refs import tac_goal_head as TG  # noqa: E402
from tanitad.train import declared_vs_built as D  # noqa: E402

FX = Path(__file__).resolve().parent / "fixtures" / "r10_light"
CAP6 = FX / "cap_labels_sample_cap6.jsonl.gz"
CAP_CODE = FX / "cap_code"
IDX = 17
CLIP_A, CLIP_B = "navtrain-aaaa000000000001", "navtrain-bbbb000000000002"


# =========================================================================== #
# the pinned indices                                                          #
# =========================================================================== #
def test_goal_index_is_17_and_pinned_to_every_vocabulary_the_trainer_reads():
    assert R.GOAL_IDX == IDX == T.v7l.TAC_GOAL_TOKENS.index("TRAFFIC_LIGHT_REACT_RED") == tuple(V9.GOAL22).index("TRAFFIC_LIGHT_REACT_RED")
    assert tuple(V9.GOAL22) == tuple(T.v7l.TAC_GOAL_TOKENS) == tuple(v6tac.TACTICAL_GOAL_TOKENS_V7)


# =========================================================================== #
# the builder                                                                 #
# =========================================================================== #
def _table(tmp_path, tokens):
    p = tmp_path / "token_table_nt.json"
    p.write_text(json.dumps({"rows": [{"token": t, "clip_id": "clip-" + t, "log_name": "L"} for t in tokens]}), encoding="utf-8")
    return str(p)


def test_builder_on_the_fixture_n_pos_n_tokens_and_a_reproducible_md5(tmp_path):
    a = BL.main(["--out", str(tmp_path / "a" / "lights.npz"), "--cap-labels", str(CAP6)])
    b = BL.main(["--out", str(tmp_path / "b" / "lights.npz"), "--cap-labels", str(CAP6)])
    assert a == b == 0
    sa, sb = (json.loads(Path(str(tmp_path / d / "lights.npz") + ".json").read_text()) for d in ("a", "b"))
    assert sa["n_tokens"] == 2089 and sa["n_pos"] == 335 and sa["n_labelled"] == 2089          # MEASURED on the capscorecard sample fixture (P7 finding 4: 335 of 2,089)
    assert sa["md5"] == sb["md5"] == hashlib.md5((tmp_path / "a" / "lights.npz").read_bytes()).hexdigest() == R.file_md5(tmp_path / "b" / "lights.npz")
    assert (tmp_path / "a" / "lights.npz").read_bytes() == (tmp_path / "b" / "lights.npz").read_bytes()
    assert sa["clip_id_source"].startswith("PROVISIONAL") and sa["goal_idx"] == IDX and sa["now_row"] == R.DEFAULT_NOW_ROW
    assert sa["sources"]["cap_labels"][0]["md5"] == R.file_md5(CAP6) and sa["builder_md5"]
    st = R.LightStore(tmp_path / "a" / "lights.npz", sa["md5"])
    assert st.n_pos == 335 and int(st.w.sum()) == 2089 and set(np.unique(st.y)) == {0, 1}


def test_builder_with_a_token_table_uses_its_clip_ids_and_an_unlabelled_token_is_w0(tmp_path):
    recs = [json.loads(ln) for ln in gzip.open(CAP6, "rt", encoding="utf-8")][:60]
    toks = [r["token"] for r in recs]
    red = [r["token"] for r in recs if r["lab"]["cap6_light"] == 1 and r["lab"]["cap6_state"] == "red"]
    assert red, "the 60-token head of the fixture must carry a red"
    lab = tmp_path / "caps.jsonl"
    with open(lab, "w", encoding="utf-8") as fh:
        for r in recs[:-1]:
            fh.write(json.dumps(r) + "\n")
        fh.write(json.dumps({"token": toks[-1], "error": "ValueError: x"}) + "\n")             # an ERRORED record: counted, w = 0
    side = BL.build(BL.rows_from_cap_labels([str(lab)]), BL.read_token_table(_table(tmp_path, toks)), tmp_path / "o.npz", sources={}, min_labelled=0.9)
    assert side["n_error_records"] == 1 and side["n_labelled"] == 59 and side["clip_id_source"] == "token_table" and side["n_pos"] == len(red)
    st = R.LightStore(tmp_path / "o.npz", side["md5"])
    assert st.get("clip-" + toks[-1]) == (0, 0) and st.get("clip-" + red[0]) == (1, 1) and st.has("clip-" + toks[0]) and not st.has("navtrain-" + toks[0])


def test_builder_refusals(tmp_path):
    with pytest.raises(SystemExit, match="n_pos == 0"):
        BL.build({"t1": (0, 1), "t2": (0, 1)}, None, tmp_path / "z.npz", sources={})
    with pytest.raises(SystemExit, match="masked subset"):
        BL.build({"t1": (1, 1), "t2": None, "t3": None}, None, tmp_path / "z.npz", sources={})
    with pytest.raises(SystemExit, match="appears twice"):
        BL.read_token_table(_table(tmp_path, ["a", "a"]))
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"token": "x", "lab": {"on_graph": True}}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="cap6_light"):
        BL.rows_from_cap_labels([str(bad)])
    with pytest.raises(SystemExit, match="exactly ONE source"):
        BL.main(["--out", str(tmp_path / "q.npz")])


def _view(G, *, red=True, ahead=20.0, off=0.0, on_route=True, lights=True):
    cl = np.stack([np.arange(0.0, 120.0, 1.0), np.zeros(120)], 1)
    base = np.array([[ahead, off], [ahead + 8.0, off]], float)
    obj = G.Obj("c1", "conn", np.zeros((4, 2)), base)
    return G.MapView(objs={"c1": obj}, lights={"c1": red} if lights else {}, centerline=cl, route_ids={"c1"} if on_route else {"zz"})


def test_light_slice_hookup_on_a_synthetic_view_every_branch():
    sys.path.insert(0, str(CAP_CODE))
    import cap_geom as G
    o = (0.0, 0.0, 0.0)
    assert BL.light_slice_label(_view(G, red=True), o, 0.0, G) == (1, 1)                        # red, 20 m ahead, on the route
    assert BL.light_slice_label(_view(G, red=False), o, 0.0, G) == (0, 1)                       # a light on the route that is NOT red: a measured negative
    assert BL.light_slice_label(_view(G, red=True, ahead=70.0), o, 0.0, G) == (0, 1)            # beyond the 40 m range
    assert BL.light_slice_label(_view(G, red=True, off=5.0), o, 0.0, G) == (0, 1)               # connector start 5 m off the centerline (> 2.0 m)
    assert BL.light_slice_label(_view(G, red=True, on_route=False), o, 0.0, G) == (0, 1)        # not on the ego route
    assert BL.light_slice_label(_view(G, lights=False), o, 0.0, G) == (0, 1)                    # no light in the frame
    assert BL.light_slice_label(_view(G, red=True, ahead=2.0), o, 0.0, G) == (0, 1)             # behind the front bumper (ahead < 0 once 4.05 m is added)


def test_the_red_state_is_read_at_the_tokens_own_frame_t0_by_source_needle():
    src = inspect.getsource(BL.rows_from_metric_cache)
    assert 'frame = frames[tok]' in src and 'lights = {int(i): bool(v) for i, v in frame["traffic_lights"]}' in src
    assert "sample_next" not in src and "sample_prev" not in src and "frames[" in src and src.count("frames[") == 1       # no other frame is ever indexed
    assert "PI ruling 2026-08-03" in BL.__doc__ and "AT THE TOKEN'S OWN FRAME" in BL.__doc__


# =========================================================================== #
# the store                                                                   #
# =========================================================================== #
def _store(tmp_path, rows, name="s.npz", now_row=R.DEFAULT_NOW_ROW):
    """rows: [(clip, y, w)] -> (path, md5)"""
    toks = [c.replace("navtrain-", "") for c, _, _ in rows]
    info = R.write_store(tmp_path / name, toks, [c for c, _, _ in rows], [y for _, y, _ in rows], [w for _, _, w in rows], {"now_row": now_row})
    return info["path"], info["md5"]


def test_store_refuses_a_wrong_md5_a_missing_md5_and_n_pos_zero(tmp_path):
    p, md5 = _store(tmp_path, [(CLIP_A, 1, 1), (CLIP_B, 0, 1)])
    assert R.LightStore(p, md5).n_pos == 1
    with pytest.raises(SystemExit, match="md5 mismatch"):
        R.LightStore(p, "1" * 32)
    with pytest.raises(SystemExit, match="not set"):
        R.LightStore(p, None)
    p0, m0 = _store(tmp_path, [(CLIP_A, 0, 1), (CLIP_B, 0, 1)], "zero.npz")
    with pytest.raises(SystemExit, match="n_pos == 0"):
        R.LightStore(p0, m0)
    with pytest.raises(SystemExit, match="y and w must be 0/1"):
        R.write_store(tmp_path / "bad.npz", ["a"], ["a"], [1], [0], {})                           # a positive must carry w = 1


# =========================================================================== #
# argv -> namespace -> pin                                                    #
# =========================================================================== #
def _ns(**kw):
    a = dict(r10_light_labels="/x/l.npz", r10_light_labels_md5="0" * 32, tac_decoder_v6=True, w_tac_v6=1.0, refcv8=True, r8_v9_labels="/x/v9.npz", v2_cache="/x/c")
    a.update(kw)
    return argparse.Namespace(**a)


def test_the_default_parses_off_and_the_flags_exist_with_off_defaults():
    a = T.build_parser().parse_args(["--arm", "hier", "--out", "z"])
    assert (a.r10_light_labels, a.r10_light_labels_md5) == (None, None)
    R.pin_args(a)                                                                                    # OFF + no orphan: nothing refused
    b = T.build_parser().parse_args(["--arm", "hier", "--out", "z", "--r10-light-labels", "/x/l.npz", "--r10-light-labels-md5", "a" * 32])
    assert (b.r10_light_labels, b.r10_light_labels_md5) == ("/x/l.npz", "a" * 32)                    # argv -> namespace


@pytest.mark.parametrize("kw,needle", [
    (dict(r10_light_labels=None), "without --r10-light-labels"),
    (dict(r10_light_labels_md5=None), "mutually required"),
    (dict(r10_light_labels_md5="xyz"), "32-hex"),
    (dict(tac_decoder_v6=False), "tac-decoder-v6"),
    (dict(w_tac_v6=0.0), "w-tac-v6"),
    (dict(refcv8=False), "refcv8"),
    (dict(r8_v9_labels=None), "r8-v9-labels"),
    (dict(v2_cache=None), "v2-cache"),
])
def test_RED_every_dead_combination_refuses(kw, needle):
    with pytest.raises(SystemExit, match=needle):
        R.pin_args(_ns(**kw))


def test_the_full_lever_passes_the_pin():
    R.pin_args(_ns())


# =========================================================================== #
# the dataset side: REAL V3Dataset.__getitem__, a stub v9 join                #
# =========================================================================== #
def _cfg():
    return v3.refc_v3_smoke_config(hier=True)


class _StubJoin:
    """What `R8LabelJoin.item` returns, with the goal cells ALL ZERO (the NAVSIM release: rec = None, 0 TL-weighted rows)."""

    def item(self, sid, k, now_s, speed_mode=None, cons=False):
        return {"r8_nav_token": torch.tensor(0), "r8_nav_raw": torch.zeros(3), "r8_nav_known": torch.tensor(False), "r8_rc_raw": torch.zeros(2),
                "r8_rc_valid": torch.tensor(False), "v9_lat": torch.tensor(0), "v9_lon": torch.tensor(0),
                "v9_lat_allowed": torch.ones(8, dtype=torch.bool), "v9_lon_allowed": torch.ones(8, dtype=torch.bool),
                "v9_goal_y": torch.zeros(22), "v9_goal_w": torch.ones(22) * torch.tensor([float(i != IDX) for i in range(22)])}      # TL_RED: w = 0 (no evidence)


def _ds():
    cfg = _cfg()
    eps = T._synth_episodes(2, cfg.core, seed=0, clip_ids=[CLIP_A, CLIP_B])
    ds = T.V3Dataset(eps, window=cfg.core.window, max_horizon=20, channels=cfg.core.encoder.in_channels)
    T.restrict_window_starts(ds, "first")
    ds.r8_join, ds.r8_v9_targets, ds.tac_goal_targets = _StubJoin(), True, True
    ds._now_s = lambda ep, t: 0.0
    return ds


SID2CLIP = {int(stable_episode_id(c)): c for c in (CLIP_A, CLIP_B)}


def _eq(a, b):
    return torch.equal(a, b) if torch.is_tensor(a) else a == b


def _k(ds):
    return int(ds.window) - 1 + int(ds._raw_offset(ds.episodes[0]))


def _args_on(path, md5, **kw):
    return _ns(r10_light_labels=path, r10_light_labels_md5=md5, **kw)


def test_attach_dataset_joins_every_window_and_item_carries_the_override(tmp_path):
    ds = _ds()
    p, md5 = _store(tmp_path, [(CLIP_A, 1, 1), (CLIP_B, 0, 0)], now_row=_k(ds))
    cen = R.attach_dataset(ds, _args_on(p, md5), SID2CLIP)
    assert cen["n_windows"] == 2 and cen["n_labelled"] == 2 and cen["frac"] == 1.0 and cen["pos"] == 1 and cen["neg"] == 0 and cen["now_row"] == _k(ds)
    ia, ib = ds[0], ds[1]
    assert float(ia["tac_goal_y"][IDX]) == 1.0 and float(ia["tac_goal_w"][IDX]) == 1.0                # the positive window
    assert float(ib["tac_goal_y"][IDX]) == 0.0 and float(ib["tac_goal_w"][IDX]) == 0.0                # the unlabelled window: w = 0
    assert R.attach_dataset(_ds(), _ns(r10_light_labels=None, r10_light_labels_md5=None), SID2CLIP) == {}       # OFF: touches nothing


def test_RED_attach_dataset_refuses_a_gap_a_wrong_instant_and_a_wrong_md5(tmp_path):
    ds = _ds()
    p, md5 = _store(tmp_path, [(CLIP_A, 1, 1)], now_row=_k(ds))                                       # one of two clips: 50 % < 99.9 %
    with pytest.raises(SystemExit, match="masked subset"):
        R.attach_dataset(ds, _args_on(p, md5), SID2CLIP)
    p2, m2 = _store(tmp_path, [(CLIP_A, 1, 1), (CLIP_B, 0, 1)], "b.npz", now_row=_k(ds) + 3)
    with pytest.raises(SystemExit, match="not at the label's instant"):
        R.attach_dataset(_ds(), _args_on(p2, m2), SID2CLIP)
    p3, m3 = _store(tmp_path, [(CLIP_A, 1, 1), (CLIP_B, 0, 1)], "c.npz", now_row=_k(ds))
    with pytest.raises(SystemExit, match="md5 mismatch"):
        R.attach_dataset(_ds(), _args_on(p3, "1" * 32), SID2CLIP)


def test_the_override_touches_ONLY_cell_17_and_off_is_bit_identical(tmp_path):
    base = _ds()
    ref = [base[i] for i in (0, 1)]
    off = _ds()                                                                                       # lever OFF: ds._r10_light unset
    assert getattr(off, "_r10_light", None) is None
    for i in (0, 1):
        got = off[i]
        assert set(got) == set(ref[i]) and all(_eq(got[k], ref[i][k]) for k in got)           # bit-identical, every key
    on = _ds()
    p, md5 = _store(tmp_path, [(CLIP_A, 1, 1), (CLIP_B, 0, 1)], now_row=_k(on))
    R.attach_dataset(on, _args_on(p, md5), SID2CLIP)
    for i in (0, 1):
        got = on[i]
        assert set(got) == set(ref[i])
        for k in got:
            if k in ("tac_goal_y", "tac_goal_w"):
                keep = torch.arange(22) != IDX
                assert torch.equal(got[k][keep], ref[i][k][keep])                                     # the other 21 cells: the release's own bits
            else:
                assert _eq(got[k], ref[i][k])
    assert float(on[0]["tac_goal_w"][IDX]) == 1.0 and float(on[1]["tac_goal_w"][IDX]) == 1.0 and float(on[1]["tac_goal_y"][IDX]) == 0.0


def test_a_g3_excluded_clip_keeps_weight_zero(tmp_path):
    p, md5 = _store(tmp_path, [(CLIP_A, 1, 1), (CLIP_B, 0, 1)])
    src = R.LightSource(R.LightStore(p, md5), SID2CLIP)
    y, w = R.override_goal(src, int(stable_episode_id(CLIP_A)), torch.zeros(22), torch.zeros(22), excluded=True)
    assert float(y[IDX]) == 1.0 and float(w[IDX]) == 0.0
    y0, w0 = torch.zeros(22), torch.ones(22)
    y2, w2 = R.override_goal(src, 999, y0, w0)                                                        # a window with no record: unchanged, and a NEW tensor
    assert torch.equal(y2, y0) and torch.equal(w2, w0) and y2 is not y0


# =========================================================================== #
# THE DEAD-OVERRIDE TRAP: the census -> class mask                            #
# =========================================================================== #
def _census(tl_pos=0, tl_neg=0):
    cen = {t: {"pos": 40, "neg": 60, "ignored": 0, "prevalence": 0.4, "provenance": ["v9"], "supervised_negative": True, "negatives_policy": "v9-release",
               "entailed_false_by": []} for t in T.v7l.TAC_GOAL_TOKENS}
    cen["TRAFFIC_LIGHT_REACT_RED"].update(pos=tl_pos, neg=tl_neg)
    return cen


def test_the_NAVSIM_release_census_masks_TL_RED_off_and_the_patch_turns_it_on():
    stats = {"n_windows": 100, "pos": 16, "neg": 84}
    un = TG.mask_report(_census())
    assert un["mask"][IDX] is False and "TRAFFIC_LIGHT_REACT_RED" in un["masked_why"]                  # THE TRAP: the override alone would be multiplied by 0
    assert T.r8train.v9_goal_pos_weight(_census(), T.v7l.TAC_GOAL_TOKENS, 50.0)[IDX] == 0.0
    pat = R.patch_census(_census(), stats)
    on = TG.mask_report(pat)
    assert on["mask"][IDX] is True and "TRAFFIC_LIGHT_REACT_RED" in on["trainable"]
    assert T.r8train.v9_goal_pos_weight(pat, T.v7l.TAC_GOAL_TOKENS, 50.0)[IDX] == pytest.approx(84 / 16)
    assert pat["TRAFFIC_LIGHT_REACT_RED"]["provenance"] == ["r10-light-labels"] and _census()["TRAFFIC_LIGHT_REACT_RED"]["pos"] == 0           # a copy: the input is not mutated
    assert R.patch_census(_census(), {}) == _census()                                                 # OFF: unchanged


def test_the_trainer_derives_the_mask_AFTER_the_patch_and_carries_every_hop():
    src = inspect.getsource(T.train)
    i_cen = src.index("_cen8 = r8train.v9_goal_census(")
    i_att = src.index("_r10l.attach_dataset(ds, args,")
    i_pat = src.index("_cen8 = _r10l.patch_census(_cen8, _r10l_stats)")
    i_msk = src.index("_msk8 = _tac_goal_head.mask_report(_cen8)")
    i_mod = src.index("_r10l.attach_model(model, args, _r10l_stats)")
    assert i_cen < i_att < i_pat < i_msk < i_mod                                                      # the patch reaches the census BEFORE the mask is derived
    assert "_r10l_stats = {}" in src and '"r10_light_labels": (_r10l.stamp(model, args)' in src
    full = inspect.getsource(T)
    for needle in ("_r10l.add_arguments(g8)", "_r10l.pin_args(args)", "_r10l.register_dvb_levers(_dvb.register)",
                   "_r10l.override_goal(self._r10_light, int(ep.episode_id), item[\"tac_goal_y\"], item[\"tac_goal_w\"], _x8)",
                   "_r10l.telemetry(batch[\"tac_goal_y\"]"):
        assert needle in full, needle
    from tanitad.eval import refcv7_loader as LD
    assert "tr._r10l.attach_model_from_stamp(model, args, config)" in inspect.getsource(LD)


# =========================================================================== #
# the gradient: argv -> target -> the TL_RED term -> the TL_RED query weights  #
# =========================================================================== #
def _dec():
    cfg = v6tac.TacticalDecoderConfig(d_model=32, n_layers=1, n_heads=4, ff_mult=2, d_agent=0, d_bev=16)
    torch.manual_seed(0)
    return v6tac.TacticalBehaviourDecoder(cfg)


def _cond(b):
    from tanitad.refs import refcv6_max_speed as v6ms
    nav = torch.nn.functional.one_hot(torch.zeros(b, dtype=torch.long), v6tac.N_NAV_COMMANDS).float()
    vm = v6ms.speed_max_onehot(torch.full((b,), 2, dtype=torch.long))
    return v6tac.build_condition(nav, vm, torch.full((b, 1), 8.0), torch.full((b, 1), 0.4))


def _tl_term_and_grads(dec, batch, mask):
    """The TL_RED goal BCE exactly as the trainer computes the goal term (`tac_goal_loss`, the model's class mask), and `.backward()` of it ALONE."""
    out = dec(_cond(int(batch["tac_goal_y"].shape[0])), bev_tokens=torch.randn(int(batch["tac_goal_y"].shape[0]), 5, 16, generator=torch.Generator().manual_seed(3)))
    loss, n = TG.tac_goal_loss(out["goal_logits"], batch["tac_goal_y"], batch["tac_goal_w"], class_mask=torch.tensor(mask, dtype=torch.float32))
    for p in dec.parameters():
        p.grad = None
    loss.backward()
    return float(loss.detach()), int(n), dec.queries.weight.grad.clone(), dec.validity_head.weight.grad.clone()


def test_GREEN_a_positive_batch_has_a_nonzero_gradient_on_the_TL_RED_query_and_a_w0_control_is_EXACTLY_zero(tmp_path):
    ds = _ds()
    p, md5 = _store(tmp_path, [(CLIP_A, 1, 1), (CLIP_B, 0, 0)], now_row=_k(ds))                       # A: a labelled positive; B: w = 0 (the control window)
    R.attach_dataset(ds, _args_on(p, md5), SID2CLIP)
    mask_only_tl = TG.mask_report({t: dict(_census()[t], pos=0, neg=0) for t in T.v7l.TAC_GOAL_TOKENS} | {"TRAFFIC_LIGHT_REACT_RED": R.patch_census(_census(), {"n_windows": 100, "pos": 16, "neg": 84})["TRAFFIC_LIGHT_REACT_RED"]})
    assert [t for t, m in zip(T.v7l.TAC_GOAL_TOKENS, mask_only_tl["mask"]) if m] == ["TRAFFIC_LIGHT_REACT_RED"]    # a mask that derives from the patched census: ONLY cell 17 live
    pos_batch = torch.utils.data.default_collate([ds[0]])
    ctl_batch = torch.utils.data.default_collate([ds[1]])
    dec = _dec()
    l1, n1, gq, gv = _tl_term_and_grads(dec, pos_batch, mask_only_tl["mask"])
    assert n1 == 1 and l1 > 0.0
    assert float(gq[IDX].abs().sum()) > 0.0 and float(gv.abs().sum()) > 0.0                           # NON-ZERO on the TL_RED query weights (and the shared head)
    l0, n0, gq0, gv0 = _tl_term_and_grads(dec, ctl_batch, mask_only_tl["mask"])
    assert (l0, n0) == (0.0, 0) and float(gq0.abs().sum()) == 0.0 and float(gv0.abs().sum()) == 0.0   # EXACTLY 0.0: the labeller-OFF control reads the zero it must
    off = torch.utils.data.default_collate([_ds()[0]])                                               # lever OFF: the same window's TL_RED w is 0 -> the same exact zero
    lo, no, gqo, _ = _tl_term_and_grads(dec, off, mask_only_tl["mask"])
    assert (lo, no) == (0.0, 0) and float(gqo.abs().sum()) == 0.0


def test_the_masked_off_class_is_the_dead_override_exactly_zero_gradient_even_with_a_positive(tmp_path):
    """The trap, behaviourally: the override IS in the batch, the mask is the UNPATCHED NAVSIM one -> the loss multiplies it by 0 -> a zero gradient."""
    ds = _ds()
    p, md5 = _store(tmp_path, [(CLIP_A, 1, 1), (CLIP_B, 0, 1)], now_row=_k(ds))
    R.attach_dataset(ds, _args_on(p, md5), SID2CLIP)
    batch = torch.utils.data.default_collate([ds[0]])
    assert float(batch["tac_goal_w"][0, IDX]) == 1.0 and float(batch["tac_goal_y"][0, IDX]) == 1.0
    unpatched = TG.mask_report(_census())["mask"]
    only17 = [m if i == IDX else False for i, m in enumerate(unpatched)]
    loss, n, gq, _ = _tl_term_and_grads(_dec(), batch, only17)
    assert (loss, n) == (0.0, 0) and float(gq.abs().sum()) == 0.0


def test_telemetry_reads_n_pos_n_sup_and_the_tl_bce():
    y, w = torch.zeros(3, 22), torch.zeros(3, 22)
    y[0, IDX], w[0, IDX], w[1, IDX] = 1.0, 1.0, 1.0
    mask = torch.ones(22)
    t = R.telemetry(y, w, mask, torch.zeros(3, 22))
    assert t["r10_light_n_pos"] == 1.0 and t["r10_light_n_sup"] == 2.0 and t["r10_light_bce"] == pytest.approx(float(np.log(2)))
    assert R.telemetry(y, w, torch.zeros(22), torch.zeros(3, 22))["r10_light_n_sup"] == 0.0           # a masked-off class: n_sup 0 (what G-LIVE refuses)
    assert R.telemetry(y * 0, w, mask)["r10_light_n_pos"] == 0.0 and "r10_light_bce" not in R.telemetry(y, w, mask)


# =========================================================================== #
# G-DVB                                                                       #
# =========================================================================== #
def test_GDVB_entries_the_gates_own_coverage_accepts_them_and_the_mismatch_arms():
    assert D.REGISTRY["r10_light_labels"].kind == "built" and D.REGISTRY["r10_light_labels_md5"].kind == "elsewhere"
    assert D.coverage(T.build_parser()) == []                                                         # the gate refuses a flag with no entry: none is uncovered
    m = argparse.Namespace()
    on = _ns(r10_light_labels_md5="a" * 32)
    assert R.dvb_check(m, on)                                                                         # declared, not built
    m._tac_goal_class_mask, m._tac_goal_pos_weight = torch.ones(22), torch.full((22,), 5.0)
    R.attach_model(m, on, {"md5": "a" * 32, "pos": 16, "neg": 84})
    assert R.dvb_check(m, on) == []
    assert R.dvb_check(m, _ns(r10_light_labels=None, r10_light_labels_md5=None))                      # built, not declared
    assert R.dvb_check(m, _ns(r10_light_labels_md5="b" * 32))                                         # a different file than the build recorded
    m2 = argparse.Namespace(_tac_goal_class_mask=torch.tensor([1.0] * IDX + [0.0] + [1.0] * 4), _tac_goal_pos_weight=torch.full((22,), 5.0))
    R.attach_model(m2, on, {"md5": "a" * 32, "pos": 16, "neg": 84})
    assert any("class_mask" in str(x) for x in R.dvb_check(m2, on))                                   # the dead-override defect, read back off the built model
    m3 = argparse.Namespace(_tac_goal_class_mask=torch.ones(22), _tac_goal_pos_weight=torch.zeros(22))
    R.attach_model(m3, on, {"md5": "a" * 32, "pos": 16, "neg": 84})
    assert any("pos_weight" in str(x) for x in R.dvb_check(m3, on))
    R.attach_model(m, _ns(r10_light_labels=None, r10_light_labels_md5=None), {"md5": "x", "pos": 1, "neg": 1})        # OFF: attach_model builds nothing
    st = R.stamp(m, on)
    assert st["goal_idx"] == IDX and st["declared"]["md5"] == "a" * 32 and R.stamp(argparse.Namespace(), on) is None


def test_the_eval_loader_twin_reads_the_stamp_and_refuses_a_missing_one():
    m = argparse.Namespace(_tac_goal_class_mask=torch.ones(22), _tac_goal_pos_weight=torch.full((22,), 2.0))
    on = _ns(r10_light_labels_md5="a" * 32)
    cfg = {"r10_light_labels": {"md5": "a" * 32, "n_pos": 16, "n_neg": 84}}
    R.attach_model_from_stamp(m, on, cfg)
    assert R.dvb_check(m, on) == []
    with pytest.raises(SystemExit, match="no `r10_light_labels` stamp"):
        R.attach_model_from_stamp(argparse.Namespace(), on, {})
    R.attach_model_from_stamp(argparse.Namespace(), _ns(r10_light_labels=None, r10_light_labels_md5=None), {})          # OFF: nothing


# =========================================================================== #
# G-LIVE                                                                      #
# =========================================================================== #
ARGV = ["--r10-light-labels", "/x/l.npz", "--r10-light-labels-md5", "a" * 32]


def _rows(**kw):
    base = {"r10_light_n_pos": 1.0, "r10_light_n_sup": 4.0, "r10_light_bce": 0.7}
    base.update(kw)
    return [dict(base, step=s) for s in (50, 100)]


def test_GLIVE_inert_without_the_flags_and_accepts_a_live_smoke():
    assert LG.r10light_live_reasons(["--steps", "5"], _rows()) == ([], {"on": False})
    r, d = LG.r10light_live_reasons(ARGV, _rows())
    assert r == [] and d["n_pos_total"] == 2.0 and d["n_sup_total"] == 8.0


@pytest.mark.parametrize("rows,argv,needle", [
    ([], ARGV, "no logged row"),
    ([{"step": 50}], ARGV, "missing or non-finite"),
    (_rows(r10_light_bce=float("nan")), ARGV, "non-finite"),
    (_rows(r10_light_n_pos=0.0), ARGV, "totals 0"),
    (_rows(r10_light_n_sup=0.0), ARGV, "masked off by the census"),
    (_rows(), ARGV[:2], "mutually required"),
    (_rows(), ARGV[2:], "mutually required"),
])
def test_RED_GLIVE_refuses_a_dead_term(rows, argv, needle):
    reasons, det = LG.r10light_live_reasons(argv, rows)
    assert reasons and any(needle in x for x in reasons), reasons
    assert det["on"] is True


def test_the_gate_wires_the_live_check_into_its_reasons():
    src = inspect.getsource(LG)
    assert "llr, lld = r10light_live_reasons(launch_argv, rows)" in src and "reasons += llr" in src
