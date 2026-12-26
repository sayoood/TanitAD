import numpy as np
import pytest

import fan_dump as FD
import fan_dump_mask as M


def _row(sel_idx=None, **over):
    r = {"sel_score_v3": np.random.default_rng(0).normal(size=149).astype(np.float32), "sel_score": np.zeros(149, np.float32),
         "reach_keep": np.ones(149, bool), "ceil_keep": np.ones(149, bool), "r8_emit_keep": np.ones(149, bool)}
    r.update(over)
    rk = M.e9_rank_np(r["sel_score_v3"], r["reach_keep"], r["ceil_keep"], r["r8_emit_keep"])
    r["sel_idx"] = np.int64(int(np.argmax(rk)) if sel_idx is None else sel_idx)
    return r


def test_survivors_follow_the_masks_and_dead_rows_fall_back():
    r = _row(ceil_keep=np.arange(149) < 10)
    keep = M.survivors_from_row(r)
    assert keep.sum() == 10 and keep[:10].all()
    r2 = _row(ceil_keep=np.zeros(149, bool))                      # ceiling-dead row: reach-only ranking
    assert M.survivors_from_row(r2).sum() == 149


def test_missing_mask_key_is_refused_not_read_as_all_true():
    r = _row()
    del r["ceil_keep"]
    with pytest.raises(FD.DumpRefused):
        M.survivors_from_row(r)
    assert "ceil_keep" in M.MASK_KEYS and "r8_emit_keep" in M.MASK_KEYS and "sel_score_v3" in M.MASK_KEYS


def test_i5_aborts_early_on_a_wrong_sel_idx_and_records_late_ones():
    d = M.MaskQFanDumper.__new__(M.MaskQFanDumper)
    d.i5_abort_first, d.n_expected = 2, 149
    d.i5 = {"n": 0, "n_agree": 0, "first_disagreements": [], "n_empty_survivor_rows": 0, "n_survivors_min": 10 ** 9, "n_survivors_sum": 0}
    d.cur = _row(sel_idx=7)
    d.cur["reach_keep"] = np.ones(149, bool)
    # the first token disagrees (sel_idx 7 is not the e9 argmax unless it happens to be): force a mismatch
    rk = M.e9_rank_np(d.cur["sel_score_v3"], d.cur["reach_keep"], d.cur["ceil_keep"], d.cur["r8_emit_keep"])
    d.cur["sel_idx"] = np.int64((int(np.argmax(rk)) + 1) % 149)
    with pytest.raises(FD.DumpRefused, match="I5"):
        d.after_model("tok", 0, "A", {})


def test_card_literal_base_score_reading_disagrees_with_the_emitted_pick_on_this_fixture():
    """The finding that corrects card sec. 3.1 / 10: argmax(base sel_score over survivors) != sel_idx, argmax(e9 rank on sel_score_v3) == sel_idx."""
    r = _row()
    r["sel_score"] = -r["sel_score_v3"]
    keep = M.survivors_from_row(r)
    assert M.masked_argmax(r["sel_score_v3"], keep) == int(r["sel_idx"])
    assert M.masked_argmax(r["sel_score"], keep) != int(r["sel_idx"])
