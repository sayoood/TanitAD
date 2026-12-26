"""tests of re_roll.py: the argv rule (C5) on the real BS argv / trainclip argv files, the every-call record on a stand-in V8FMini (which calls are scored, which are not), identity = the original bit for bit, the code path pins (C1).
Nothing is written into RE/ or into another stream's folder.
run: python -I -X utf8 -m pytest -q test_re_roll.py --basetemp C:/Users/Admin/deepbank/re_bt -p no:cacheprovider"""
import os
import sys
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import re_roll as ER  # noqa: E402
sys.path.insert(0, ER.NR + "/ridgehead")
import fit_rh as F  # noqa: E402

RR = ER.RR
RR.np = np
N60, DT = 60, 0.2
M = 10


# ----------------------------------------------------------------- argv rule, kind, code path
def test_rendered_argv_differs_only_in_tag_and_paths_all_four_forms():
    for k in (0, 1):
        for form in ER.FORMS:
            b, r = ER.bs_argv(form, k), ER.re_argv(form, k)
            d, v = RR.diff_tokens(r, b)
            assert not v and len(r) == len(b)
            assert {x["flag"] for x in d} == set(RR.OK_FLAGS)
            assert all("I10RGE_" in x["rw"] and "I10BS_" not in x["rw"] for x in d)
            assert r[r.index("--ckpt") + 1] == b[b.index("--ckpt") + 1]                    # BS's checkpoint
            assert r[r.index("--out-dir") + 1].startswith(ER.OUT_T1 + "/I10RGE_")
    assert all(x["PASS"] for x in ER.verify().values()) and len(ER.verify()) == 8


def test_aged_train_reference_is_the_trainclip_argv_up_to_tag_and_paths():
    for k in (0, 1):
        ref, tc = ER.bs_argv("aged_train", k), RR.read_argv_file(ER.TRAIN_ARGV.format(k=k))
        d, v = RR.diff_tokens(ref, tc)
        assert not v and len(ref) == len(tc)
        for fl in ER.TRAIN_FLAGS:
            assert ref[ref.index(fl) + 1] == tc[tc.index(fl) + 1]
        assert ref[ref.index("--preroll-steps") + 1] == "30"                                # the aged form: pre-roll 30
        r = ER.re_argv("aged_train", k)
        assert "RR50E1P30TR" in r[r.index("--tag") + 1] and "RR50E1P30TR" in r[r.index("--out-dir") + 1]


@pytest.mark.parametrize("flag,val", [("--ckpt", "X"), ("--replan-steps", "11"), ("--nav", "none"), ("--scene", "frozen"), ("--limit", "off"), ("--preroll-steps", "0"), ("--tree", "Y"), ("--qmap", "Z"), ("--eval-grid", "G")])
def test_c5_mutant_any_other_token_is_a_violation(flag, val):
    for form in ER.FORMS:
        r = ER.re_argv(form, 0)
        if flag not in r:
            continue
        r[r.index(flag) + 1] = val
        d, v = RR.diff_tokens(r, ER.bs_argv(form, 0))
        assert v and any(flag in x for x in v)


def test_c5_mutant_extra_token_and_missing_file(tmp_path):
    r = ER.re_argv("fresh", 1) + ["--extra"]
    assert RR.diff_tokens(r, ER.bs_argv("fresh", 1))[1]
    assert not RR.c5_from_disk(str(tmp_path), RR.BS_T1)["pass"]                            # no RE argv on disk = fail, never a pass


def test_c5_from_disk_passes_on_written_argvs_and_fails_on_a_tamper(tmp_path):
    for k in (0, 1):
        for age in ("aged", "fresh"):
            d = tmp_path / RR.run_key(RR.KIND, age, k)
            d.mkdir()
            (d / "argv.txt").write_text("\n".join(ER.re_argv(age, k, out_root=str(tmp_path))) + "\n", encoding="utf-8")
    assert RR.KIND == "RGE" and RR.c5_from_disk(str(tmp_path), RR.BS_T1)["pass"]
    p = tmp_path / RR.run_key(RR.KIND, "aged", 1) / "argv.txt"
    p.write_text(p.read_text(encoding="utf-8").replace("--replan-steps\n10", "--replan-steps\n9"), encoding="utf-8")
    assert not RR.c5_from_disk(str(tmp_path), RR.BS_T1)["pass"]


def test_kind_rge_is_unused_elsewhere_and_rw_roll_is_unchanged():
    assert ER.KIND == "RGE" and RR.KIND == "RGE" and RR.run_key("RGE", "aged_train", 0) == "I10RGE_RR50E1P30TR_s0"
    for p in (RR.NR + "/statepart/statepart.py", RR.NR + "/bsr/bs_read.py", RR.NR + "/ridgehead/rh_roll.py", RR.NR + "/ridgehead_w/rw_roll.py", RR.NR + "/ridgehead_c/rc_roll.py", "F:/TanitAD-scratch/rollhist/lever3/read/l3_aged.py"):
        assert "RGE" not in open(p, encoding="utf-8").read().replace("RGE_ROLL", "")
    assert RR.sha256_file(RR.__file__) == ER.RW_ROLL_SHA                                    # C1: the code path of the RE rollouts is rw_roll.py, byte for byte
    ER.check_code_path()


def test_check_code_path_refuses_a_changed_rw_roll(monkeypatch):
    monkeypatch.setattr(ER, "RW_ROLL_SHA", "0" * 64)
    with pytest.raises(SystemExit):
        ER.check_code_path()


def test_training_forms_need_identity_and_paths_are_guarded(tmp_path):
    for f in ("aged_train", "fresh_train"):
        with pytest.raises(SystemExit):
            ER.run(0, f, identity=False)
    with pytest.raises(SystemExit):
        ER.run(0, "aged", identity=True, out_root=RR.OUT_T1)                                # RW's own out folder
    with pytest.raises(SystemExit):
        ER.run(0, "aged", identity=True, out_root=str(tmp_path))                            # not under RE/out
    with pytest.raises(SystemExit):
        ER.guard(ER.NR + "/bsr/out/t1")


# ----------------------------------------------------------------- the real code the record depends on (text pins)
def test_the_real_swap_point_rollout_loop_and_floor_are_as_assumed():
    src = open(RR.READ_TREE + "/stack/tanitad/models/v8f_mini.py", encoding="utf-8").read()
    i = src.index("    def _along_shift(self, h: Tensor)")
    body = src[i:i + 900]
    assert "dv = self.along_head(h.float())" in body and "x = dv * t60[None]" in body
    t1 = open(RR.READ_TREE + "/stack/scripts/v8f_t1_eval.py", encoding="utf-8").read()
    j = t1.index("def rollout(planner, states")
    roll = t1[j:j + 2200]
    assert "for n in range(H // m):" in roll and "plan = planner(batch)" in roll and "st.commit_plan(pl.astype(np.float64), m)" in roll          # H // m ticks, each one planner call, each committed
    assert "if plan0 is None:" in roll and "return plan0, [st.executed_ego() for st in states]" in roll
    k = t1.index("def floor_planner(model, device):")
    assert "forward_infer" not in t1[k:k + 500] and "model.prior(" in t1[k:k + 500]           # the floor rollout is never a scored forward_infer call
    off = open(RR.NR + "/offset_replay.py", encoding="utf-8").read()
    assert off.count("M.PrerollRun.rebase = rebase\n") == 1 and off.count("    save()\n    print(f\"OFFSET-REPLAY recorded") == 1 and "if not (final and kind == \"model\"):" in off
    b = open(RR.INP + "/build/v8f_t1_eval_reader_rule_rzgfhq.py", encoding="utf-8").read()
    assert "self.rebase(kind, states, [int(st.lr_t0) - P + SEG * (sg + 1) for st in states], sg + 1, sg + 1 == nseg)" in b          # the final re-base precedes the main rollout
    assert "plan0, exe = orig(planner, states, *args, **kw_main)" in b


# ----------------------------------------------------------------- the stand-in class
class Fake:
    """V8FMini's _along_shift, and a forward_infer that calls it once"""
    def __init__(self, d=16, seed=0):
        torch.manual_seed(seed)
        self.along_head = torch.nn.Sequential(torch.nn.Linear(d, 8), torch.nn.GELU(), torch.nn.Linear(8, 1))

    def _along_shift(self, h):
        dv = self.along_head(h.float())
        t60 = torch.arange(1, N60 + 1, device=h.device, dtype=torch.float32) * (DT / 2.0)
        x = dv * t60[None]
        return torch.stack([x, torch.zeros_like(x)], -1)

    def forward_infer(self, batch):
        return {"plan": self._along_shift(batch["h"]), "x": 1}


def fake_module():
    m = types.ModuleType("fake.v8f_mini")
    m.V8FMini = type("V8FMini", (Fake,), {})
    m.N60, m.DT = N60, DT
    return m


def reset(kind="identity", R=None, n_ticks=3):
    RR.MODE.update(kind=kind, R=R)
    RR.ST.update(pending=None, cap=[], bad=[])
    for d in (RR.ROWS, RR.HREC):
        for k in d:
            d[k].clear()
    ER.ST2.update(m=M, n_ticks=n_ticks)
    ER.reset2()
    ER.ST2["aged"] = True


def aged_states(cis=(4, 5, 6), t0s=(40, 50, 60)):
    out = []
    for c, t in zip(cis, t0s):
        v = np.full(200, np.nan)
        v[: t + 1] = 8.0 + 0.01 * np.arange(t + 1) + c
        lr = np.zeros((400, 5))
        lr[:, 3] = 7.0 + 0.02 * np.arange(400) / 2 + c
        out.append(types.SimpleNamespace(ci=c, t0=t, lr_t0=t, j=t, d={"v": v}, lr_track=lr))
    return out


def advance(states, m=M):
    for st in states:
        st.d["v"][st.j + 1: st.j + m + 1] = st.d["v"][st.j] + 0.5 * np.arange(1, m + 1)
        st.j += m


def tick_loop(obj, states, n=3, rng=None):
    """what the pinned rollout does: n ticks of (planner -> forward_infer, commit m steps)"""
    outs = []
    for _ in range(n):
        outs.append(obj.forward_infer({"h": torch.randn(len(states), 16, generator=rng)}))
        advance(states)
    return outs


def test_identity_mode_is_the_original_bit_for_bit_and_records_every_tick():
    m = fake_module()
    ref = m.V8FMini()
    h = torch.randn(7, 16)
    want = ref._along_shift(h)
    ER.patch_model(m)
    reset("identity")
    got = m.V8FMini._along_shift(ref, h)
    assert torch.equal(got, want) and got.dtype == want.dtype
    assert torch.equal(ref.forward_infer({"h": h})["plan"], want)                            # nothing armed: nothing recorded, output unchanged
    assert not ER.EH


def test_every_scored_tick_of_an_armed_window_batch_is_recorded_and_nothing_else():
    m = fake_module()
    ER.patch_model(m)
    reset("identity")
    obj = m.V8FMini()
    st = aged_states()
    obj.forward_infer({"h": torch.randn(3, 16)})                                              # a pre-roll style call, nothing armed
    assert not ER.EH
    ER.after_rebase(st, [s.lr_t0 for s in st], [st_.d["v"][st_.j] - st_.lr_track[2 * st_.j, 3] for st_ in st])                   # the final re-base arms
    hs = []
    for tk in range(3):
        h = torch.randn(3, 16)
        hs.append(h.numpy())
        obj.forward_infer({"h": h})
        advance(st)
    assert len(ER.EH) == 3 and ER.ST2["left"] == 0 and not RR.ST["bad"]
    cal = {k: np.asarray(v) for k, v in ER.ER.items() if k != "dv_hat"}
    assert cal["ci"].tolist() == [4, 5, 6] * 3 and cal["tick"].tolist() == [0] * 3 + [1] * 3 + [2] * 3
    assert cal["t0"].tolist() == [40, 50, 60] * 3 and (cal["j"] - cal["t0"] == 10 * cal["tick"]).all()
    for tk in range(3):
        assert np.array_equal(ER.EH[tk], hs[tk].astype(np.float32))
    for i, s in enumerate(st):                                                                # the own and logged speed at tick 2 come from the state at that call (j = t0 + 20)
        r = 6 + i
        j = s.lr_t0 + 20
        assert cal["own_v"][r] == pytest.approx(s.d["v"][j - 10] + 0.5 * 10) and cal["own_v"][r] != cal["logged_v"][r]
        assert cal["logged_v"][r] == pytest.approx(s.lr_track[2 * j, 3])
    obj.forward_infer({"h": torch.randn(3, 16)})                                              # a 4th call (the next batch's pre-roll, the floor ...) is not recorded
    assert len(ER.EH) == 3


def test_tick0_rows_equal_rw_rolls_first_call_record_and_the_dv_check_is_exact():
    m = fake_module()
    ER.patch_model(m)
    reset("identity")
    obj = m.V8FMini()
    st = aged_states()
    dvs = [s.d["v"][s.j] - s.lr_track[2 * s.j, 3] for s in st]
    ER.after_rebase(st, [s.lr_t0 for s in st], dvs)
    h0 = torch.randn(3, 16)
    obj.forward_infer({"h": h0})
    assert RR.ROWS["ci"] == [4, 5, 6] and RR.ROWS["t0"] == [40, 50, 60] and np.allclose(RR.ROWS["dv"], dvs) and np.allclose(RR.ROWS["own_v"], [s.d["v"][s.j] for s in st])
    assert np.array_equal(RR.HREC["h"][0], h0.numpy().astype(np.float32)) and len(RR.HREC["h"]) == 1
    assert ER.ST2["tick0_dv_diff"] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(ER.ER["own_v"][:3], RR.ROWS["own_v"]) and np.allclose(np.asarray(ER.ER["own_v"][:3]) - np.asarray(ER.ER["logged_v"][:3]), dvs)
    # a re-base dv that disagrees with own - logged is seen in the check number
    reset("identity")
    ER.after_rebase(aged_states(), [40, 50, 60], [0.5, 0.5, 0.5])
    m.V8FMini().forward_infer({"h": torch.randn(3, 16)})
    assert ER.ST2["tick0_dv_diff"] > 0.05


def test_readout_mode_applies_r_of_h_on_every_tick_and_records_what_it_used():
    m = fake_module()
    ER.patch_model(m)
    rng = np.random.default_rng(1)
    R = {"mu": rng.normal(size=16), "sd": rng.uniform(0.5, 2, 16), "w": rng.normal(size=16), "b": 0.37}
    reset("readout", R)
    obj = m.V8FMini()
    st = aged_states()
    ER.after_rebase(st, [40, 50, 60], [0.0, 0.0, 0.0])
    tick_loop(obj, st)
    h = np.concatenate(ER.EH)
    dvh = np.concatenate(ER.ER["dv_hat"])
    assert h.shape == (9, 16) and np.abs(dvh - F.predict(R, h)).max() < 1e-4                  # C2 form: the dv_hat used equals r(h) recomputed offline, at every tick


def test_wrong_batch_size_is_flagged_not_recorded_and_disarms():
    m = fake_module()
    ER.patch_model(m)
    reset("identity")
    obj = m.V8FMini()
    ER.after_rebase(aged_states(), [40, 50, 60], [0.0, 0.0, 0.0])
    obj.forward_infer({"h": torch.randn(2, 16)})
    assert RR.ST["bad"] and not ER.EH and ER.ST2["left"] == 0


def test_a_step_that_did_not_advance_by_m_is_flagged():
    """the record's own consistency check: j - t0 == tick * m.  A rollout whose commit did not advance the state (the regression) is caught, not recorded"""
    m = fake_module()
    ER.patch_model(m)
    reset("identity")
    obj = m.V8FMini()
    st = aged_states()
    ER.after_rebase(st, [40, 50, 60], [0.0, 0.0, 0.0])
    obj.forward_infer({"h": torch.randn(3, 16)})
    obj.forward_infer({"h": torch.randn(3, 16)})                                                # no advance() between the calls
    assert RR.ST["bad"] and RR.ST["bad"][-1][0] == "step_or_speed" and len(ER.EH) == 1


def test_a_non_finite_logged_speed_is_flagged():
    m = fake_module()
    ER.patch_model(m)
    reset("identity")
    st = aged_states()
    st[1].lr_track[2 * st[1].j, 3] = np.nan
    ER.after_rebase(st, [40, 50, 60], [0.0, 0.0, 0.0])
    m.V8FMini().forward_infer({"h": torch.randn(3, 16)})
    assert RR.ST["bad"] and not ER.EH


def test_regression_arm_a_hook_that_arms_one_tick_gives_a_third_of_the_rows():
    """a deliberate regression: with n_ticks 1 the record holds windows x 1 rows; the driver's row-count rule (windows x n_ticks) is what turns that into a failure"""
    m = fake_module()
    ER.patch_model(m)
    reset("identity", n_ticks=1)
    st = aged_states()
    ER.after_rebase(st, [40, 50, 60], [0.0, 0.0, 0.0])
    tick_loop(m.V8FMini(), st)
    assert len(ER.ER["ci"]) == 3 and len(ER.ER["ci"]) != 3 * 3


# ----------------------------------------------------------------- the fresh form
def test_fresh_pending_arms_every_call_record_and_make_states_attaches_the_logged_speed(monkeypatch):
    m = fake_module()
    ER.patch_model(m)
    reset("identity")
    ER.ST2["aged"] = False
    base_v = {c: 5.0 + 0.1 * np.arange(300) + c for c in (2, 7)}
    states = [types.SimpleNamespace(ci=c, t0=t, j=t, d={"v": np.where(np.arange(300) <= t, base_v[c], np.nan)}) for c, t in ((2, 3), (7, 35))]
    T = types.SimpleNamespace()
    T.make_states = lambda store, tracks, J, wins, nav_mode: states
    store = types.SimpleNamespace(get=lambda clip: {"v": base_v[int(clip[1:])]})
    J = {"clip": {2: "c2", 7: "c7"}}
    ER.wrap_make_states(T)
    assert T.make_states(store, None, J, [(2, 3), (7, 35)], "deadreckon") is states and np.array_equal(states[0].lg_v, base_v[2]) and states[1].lg_v is not None
    obj = m.V8FMini()

    def roll(planner, sts, *a, **k):
        return [(obj.forward_infer({"h": torch.randn(2, 16)}), advance(sts))[0] for _ in range(3)]
    T.rollout = roll
    RR.wrap_rollout(T)
    monkeypatch.setattr(RR, "fresh_pending", ER.fresh_pending)                                  # what child() does before rw_roll.child() runs
    T.rollout(None, states)
    assert RR.ROWS["ci"] == [2, 7] and RR.ROWS["dv"] == [0.0, 0.0] and len(ER.EH) == 3 and not RR.ST["bad"]
    assert np.allclose(ER.ER["own_v"][:2], [base_v[2][3], base_v[7][35]]) and np.allclose(ER.ER["logged_v"][:2], ER.ER["own_v"][:2])      # tick 0: own == logged exactly
    assert np.allclose(ER.ER["logged_v"][4:6], [base_v[2][23], base_v[7][55]])                      # tick 2: the cache's logged speed at j = t0 + 20, not the executed state's
    assert ER.ER["own_v"][4] != ER.ER["logged_v"][4]


def test_save_first_call_writes_both_files(tmp_path):
    m = fake_module()
    ER.patch_model(m)
    reset("identity")
    st = aged_states()
    ER.after_rebase(st, [40, 50, 60], [s.d["v"][s.j] - s.lr_track[2 * s.j, 3] for s in st])
    tick_loop(m.V8FMini(), st)
    ER._orig["save_first_call"](str(tmp_path / "x.npz"))                                      # rw_roll's own (needs RR.np: set at the top)
    ER.save_first_call(str(tmp_path / "rw_first_call.npz"))
    c = np.load(tmp_path / "re_calls.npz")
    assert c["h"].shape == (9, 16) and c["h"].dtype == np.float32 and c["tick"].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2] and int(c["n_ticks"]) == 3 and int(c["m"]) == 10
    assert np.allclose(c["dv"], c["own_v"] - c["logged_v"]) and str(c["mode"]) == "identity" and int(c["n_bad"]) == 0
    assert len(np.load(tmp_path / "rw_first_call.npz")["ci"]) == 3 and not os.path.exists(str(tmp_path / "re_calls.npz") + ".tmp.npz")


def test_child_sets_ticks_from_replan_steps_and_replaces_the_five_names(tmp_path, monkeypatch):
    argv = tmp_path / "argv.txt"
    argv.write_text("\n".join(["py", "build.py", "--replan-steps", "10", "--x", "1"]) + "\n", encoding="utf-8")
    seen = {}
    monkeypatch.setattr(RR, "child", lambda *a: seen.update(a=a) or 0)
    saved = {n: getattr(RR, n) for n in ("after_rebase", "fresh_pending", "patch_model", "hook_load_pinned", "save_first_call")}
    try:
        assert ER.child(str(argv), "o", "aged_train", "identity", "-", "r", 0) == 0
        assert ER.ST2["n_ticks"] == 3 and ER.ST2["m"] == 10 and seen["a"][2] == "aged"
        assert RR.patch_model is ER.patch_model and RR.after_rebase is ER.after_rebase and RR.save_first_call is ER.save_first_call and RR.hook_load_pinned is ER.hook_load_pinned
        ER.child(str(argv), "o", "fresh_train", "identity", "-", "r", 0)
        assert seen["a"][2] == "fresh"
        argv.write_text("\n".join(["py", "build.py", "--replan-steps", "7"]) + "\n", encoding="utf-8")
        with pytest.raises(AssertionError):
            ER.child(str(argv), "o", "aged", "identity", "-", "r", 0)
    finally:
        for n, f in saved.items():
            setattr(RR, n, f)
