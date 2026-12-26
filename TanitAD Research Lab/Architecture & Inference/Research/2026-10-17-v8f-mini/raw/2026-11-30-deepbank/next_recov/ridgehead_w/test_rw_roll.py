"""tests of rw_roll.py: the argv rule (C5) on the real BS argv files, the swap point on a stand-in V8FMini (identity = the original bit for bit; readout = r(h) = fit_rh.predict), the first-call record (C2 inputs).
run: python -I -X utf8 -m pytest -q test_rh_roll.py"""
import os
import sys
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_rw as FW
import fit_rh as F  # noqa: E402
import rw_roll as RR  # noqa: E402
RR.np = np


def test_rendered_argv_differs_only_in_tag_and_paths():
    for k in (0, 1):
        for age in ("aged", "fresh"):
            b, r = RR.bs_argv(age, k), RR.rw_argv(age, k)
            d, v = RR.diff_tokens(r, b)
            assert not v and len(r) == len(b)
            assert {x["flag"] for x in d} == set(RR.OK_FLAGS)
            assert all("I10RGW_" in x["rw"] and "I10BS_" not in x["rw"] for x in d)
            assert r[r.index("--ckpt") + 1] == b[b.index("--ckpt") + 1]                    # BS's checkpoint
            assert r[r.index("--out-dir") + 1].startswith(RR.OUT_T1 + "/I10RGW_")
    assert RR.verify() and all(x["PASS"] for x in RR.verify().values())


@pytest.mark.parametrize("flag,val", [("--ckpt", "X"), ("--replan-steps", "11"), ("--nav", "none"), ("--scene", "frozen"), ("--limit", "off"), ("--preroll-steps", "0"), ("--tree", "Y"), ("--qmap", "Z")])
def test_c5_mutant_any_other_token_is_a_violation(flag, val):
    b = RR.bs_argv("aged", 0)
    r = RR.rw_argv("aged", 0)
    r[r.index(flag) + 1] = val
    d, v = RR.diff_tokens(r, b)
    assert v and any(flag in x for x in v)


def test_c5_mutant_extra_token_and_missing_file(tmp_path):
    b = RR.bs_argv("fresh", 1)
    r = RR.rw_argv("fresh", 1) + ["--extra"]
    assert RR.diff_tokens(r, b)[1]
    assert not RR.c5_from_disk(str(tmp_path), RR.BS_T1)["pass"]                            # no RH argv on disk = fail, never a pass


def test_c5_from_disk_passes_on_written_argvs_and_fails_on_a_tamper(tmp_path):
    for k in (0, 1):
        for age in ("aged", "fresh"):
            d = tmp_path / RR.run_key(RR.KIND, age, k)
            d.mkdir()
            (d / "argv.txt").write_text("\n".join(RR.rw_argv(age, k, out_root=str(tmp_path))) + "\n", encoding="utf-8")
    assert RR.c5_from_disk(str(tmp_path), RR.BS_T1)["pass"]
    p = tmp_path / RR.run_key(RR.KIND, "aged", 1) / "argv.txt"
    p.write_text(p.read_text(encoding="utf-8").replace("--replan-steps\n10", "--replan-steps\n9"), encoding="utf-8")
    assert not RR.c5_from_disk(str(tmp_path), RR.BS_T1)["pass"]


# ----------------------------------------------------------------- the swap point on a stand-in class
N60, DT = 60, 0.2


class Fake:
    """a stand-in with V8FMini's _along_shift and a forward_infer that calls it once, like the real one"""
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


def reset(kind, R=None):
    RR.MODE.update(kind=kind, R=R)
    RR.ST.update(pending=None, cap=[], bad=[])
    for d in (RR.ROWS, RR.HREC):
        for k in d:
            d[k].clear()


def make_R(d=16, seed=1):
    rng = np.random.default_rng(seed)
    return {"mu": rng.normal(size=d), "sd": rng.uniform(0.5, 2, d), "w": rng.normal(size=d), "b": 0.37}


def test_identity_mode_is_the_original_bit_for_bit():
    m = fake_module()
    ref = m.V8FMini()
    h = torch.randn(7, 16)
    want = ref._along_shift(h)
    RR.patch_model(m)
    reset("identity")
    got = m.V8FMini._along_shift(ref, h)
    assert torch.equal(got, want) and got.dtype == want.dtype
    assert torch.equal(ref.forward_infer({"h": h})["plan"], want)


def test_readout_mode_applies_r_of_h_and_matches_the_offline_formula():
    m = fake_module()
    RR.patch_model(m)
    R = make_R()
    reset("readout", R)
    obj = m.V8FMini()
    h = torch.randn(9, 16) * 2 + 1
    out = obj._along_shift(h)
    dv = out[:, :, 0] / (torch.arange(1, N60 + 1, dtype=torch.float32) * (DT / 2.0))[None]
    assert out.shape == (9, N60, 2) and (out[:, :, 1] == 0).all()
    off = F.predict(R, h.numpy().astype(np.float32))
    assert np.abs(dv[:, 5].numpy() - off).max() < 1e-4                                      # C2's tolerance, with a margin
    assert np.abs(RR.readout_dv(h, R).numpy().reshape(-1) - off).max() < 1e-5
    assert not torch.equal(out, Fake(seed=0)._along_shift(h))                               # it is not BS's head


def test_swap_ignores_along_head_weights_in_readout_mode():
    m = fake_module()
    RR.patch_model(m)
    R = make_R()
    reset("readout", R)
    a, b = m.V8FMini(), m.V8FMini()
    for p in b.along_head.parameters():
        torch.nn.init.constant_(p, 3.0)
    h = torch.randn(4, 16)
    assert torch.equal(a._along_shift(h), b._along_shift(h))


def test_first_call_record_keys_h_and_the_used_dv_hat():
    m = fake_module()
    RR.patch_model(m)
    R = make_R()
    reset("readout", R)
    obj = m.V8FMini()
    h0 = torch.randn(3, 16)
    obj.forward_infer({"h": h0})                                  # a call with nothing pending records nothing
    assert not RR.HREC["h"]
    states = [types.SimpleNamespace(ci=ci, d={"v": np.arange(100.0) + ci}) for ci in (4, 5, 6)]
    RR.after_rebase(states, [10, 20, 30], [0.1, 0.2, 0.3])
    h1 = torch.randn(3, 16)
    obj.forward_infer({"h": h1})
    assert RR.ROWS["ci"] == [4, 5, 6] and RR.ROWS["t0"] == [10, 20, 30] and np.allclose(RR.ROWS["dv"], [0.1, 0.2, 0.3]) and np.allclose(RR.ROWS["own_v"], [14.0, 25.0, 36.0])
    assert np.array_equal(RR.HREC["h"][0], h1.numpy())
    assert np.abs(RR.HREC["dv_hat"][0] - F.predict(R, RR.HREC["h"][0])).max() < 1e-4          # C2: recomputed offline from the recorded h
    obj.forward_infer({"h": torch.randn(3, 16)})                  # the next call is not recorded
    assert len(RR.HREC["h"]) == 1


def test_wrong_batch_size_is_flagged_not_recorded():
    m = fake_module()
    RR.patch_model(m)
    reset("readout", make_R())
    obj = m.V8FMini()
    RR.after_rebase([types.SimpleNamespace(ci=1, d={"v": np.zeros(50)})] * 2, [10, 11], [0.0, 0.0])
    obj.forward_infer({"h": torch.randn(3, 16)})
    assert RR.ST["bad"] and not RR.HREC["h"]


def test_the_real_swap_point_text_is_unchanged():
    """the stand-in mirrors the real _along_shift: if the tree's source changes, this fails"""
    src = open(RR.READ_TREE + "/stack/tanitad/models/v8f_mini.py", encoding="utf-8").read()
    i = src.index("    def _along_shift(self, h: Tensor)")
    body = src[i:i + 900]
    assert "dv = self.along_head(h.float())" in body and "t60 = torch.arange(1, N60 + 1, device=h.device, dtype=torch.float32) * (DT / 2.0)" in body and "x = dv * t60[None]" in body
    assert "torch.stack([x, torch.zeros_like(x)], -1)" in body
    off = open(RR.NR + "/offset_replay.py", encoding="utf-8").read()
    assert off.count("M.PrerollRun.rebase = rebase\n") == 1 and off.count("    save()\n    print(f\"OFFSET-REPLAY recorded") == 1


# ----------------------------------------------------------------- RW additions: the fresh form and the fresh_train recording
def test_kind_rgw_is_unused_elsewhere_and_is_the_rw_kind():
    assert RR.KIND == "RGW"
    for p in (RR.NR + "/statepart/statepart.py", RR.NR + "/bsr/bs_read.py", RR.NR + "/ridgehead/rh_roll.py", "F:/TanitAD-scratch/rollhist/lever3/read/l3_aged.py"):
        assert "RGW" not in open(p, encoding="utf-8").read()


def test_fresh_train_argv_is_bs_fresh_with_exactly_the_four_inputs_swapped():
    for k in (0, 1):
        ref, b = RR.bs_argv("fresh_train", k), RR.bs_argv("fresh", k)
        d, v = RR.diff_tokens(ref, b, ok_flags=tuple(RR.TRAIN_SWAP) + RR.OK_FLAGS)
        assert not v and {x["flag"] for x in d} == set(RR.TRAIN_SWAP) | set(RR.OK_FLAGS)
        r = RR.rw_argv("fresh_train", k)
        d2, v2 = RR.diff_tokens(r, ref)
        assert not v2 and {x["flag"] for x in d2} == set(RR.OK_FLAGS) and all("RR50E1TR" in x["rw"] and "I10RGW_" in x["rw"] for x in d2)
        assert r[r.index("--eval-grid") + 1] == RR.GRID_FRESH_TRAIN and "--preroll-steps" not in r        # the fresh form: no pre-roll
        assert r[r.index("--ckpt") + 1] == b[b.index("--ckpt") + 1]


def test_fresh_train_refuses_a_non_identity_run():
    with pytest.raises(SystemExit):
        RR.run(0, "fresh_train", identity=False)


def test_fresh_pending_reads_the_state_and_wrap_rollout_arms_the_record():
    st = [types.SimpleNamespace(ci=c, t0=t, j=t, d={"v": np.arange(100.0) + c}) for c, t in ((2, 3), (7, 35))]
    p = RR.fresh_pending(st)
    assert p == [(2, 3, 0.0, 5.0), (7, 35, 0.0, 42.0)]                       # own - logged = 0.0 exactly at tick 0; own_v from the state's own array
    T = types.SimpleNamespace()
    seen = []
    T.rollout = lambda planner, states, *a, **k: seen.append(RR.ST["pending"]) or "ret"
    RR.ST.update(pending=None)
    RR.wrap_rollout(T)
    assert T.rollout(None, st) == "ret" and seen[0] == p


def test_fresh_first_call_record_end_to_end_on_the_stand_in():
    m = fake_module()
    RR.patch_model(m)
    R = make_R()
    reset("readout", R)
    obj = m.V8FMini()
    st = [types.SimpleNamespace(ci=c, t0=t, j=t, d={"v": np.arange(100.0) + c}) for c, t in ((2, 3), (7, 35), (9, 3))]
    T = types.SimpleNamespace(rollout=lambda planner, states, *a, **k: [obj.forward_infer({"h": torch.randn(3, 16)}) for _ in range(3)])      # three ticks
    RR.wrap_rollout(T)
    T.rollout(None, st)
    assert RR.ROWS["ci"] == [2, 7, 9] and RR.ROWS["t0"] == [3, 35, 3] and RR.ROWS["dv"] == [0.0, 0.0, 0.0] and len(RR.HREC["h"]) == 1          # ticks 1 and 2 are not recorded
    assert np.abs(RR.HREC["dv_hat"][0] - F.predict(R, RR.HREC["h"][0])).max() < 1e-4
    T.rollout(None, st)                                                      # a second rollout (the next batch / the floor) arms again, rows append
    assert len(RR.HREC["h"]) == 2 and len(RR.ROWS["ci"]) == 6
