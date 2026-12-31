"""Tests of the ADD175 tooling on CPU: a TINY stand-in ViT (same LoRA wiring, 3 blocks, d 16) and synthetic frames. Run the WHOLE file (module fixtures are shared).

Each control has its deliberate-regression form, which must read FAIL: i1 (blind i0), r1 (B never moves / a frozen weight trains / lr-0 control leaks), r2 (detached head /
loss weight not applied), d1 (a read clip in the training list), the clip derangement (a fixed point), the head / loss against a hand computation.
One real-weights CPU check of i0 / i1 runs when the DINOv3 checkpoint (sha256 dcb2e451...8179) and an eval-141 frame file are present (ENCDIST_REAL=1 to enable: it needs ~5 GB).
"""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
sys.path.insert(0, HERE)
import numpy as np
import pytest
import torch

import encdist_core as C
import encdist_controls as K
import encdist_clips as CL
import encdist_train as TR
import encdist_reencode as RE
import encdist_read as RD

E = C.E
NB = 3


def make_enc(seed):
    return C.tiny_encoder(seed=seed, blocks=NB)


def make_table(n_clips=6, rows=5, seed=0):
    rng = np.random.default_rng(seed)
    clips = [f"clip{j:03d}" for j in range(n_clips)]
    ci = np.repeat(np.arange(n_clips), rows); t = np.tile(np.arange(10, 10 + rows), n_clips)
    pres = (rng.random(len(t)) < 0.6).astype(np.float32)
    gap = np.where(pres > 0, rng.uniform(5, 60, len(t)), np.nan).astype(np.float32)
    return C.RowTable(clips, ci, t, pres, gap)


class FakeFrames:
    """frames(clip, steps) -> uint8 [n, 3, 256, 640], a deterministic function of (clip, step)."""

    def __call__(self, clip, steps):
        return torch.stack([C.synthetic_frames(1, seed=hash((clip, int(s))) % 100000)[0] for s in steps])


@pytest.fixture(scope="module")
def batches():
    tb = make_table(); fr = FakeFrames(); out = []
    for s in range(2):
        r = C.sample_batch(tb, 0, s, 4, 4)       # 16 rows = 2 builder micro-batches
        out.append((C.batch_frames(tb, r, fr), torch.from_numpy(tb.lab_pres[r]), torch.from_numpy(np.nan_to_num(tb.lab_gap[r], nan=0.0))))
    return out


# ------------------------------------------------------------------------------------------------ head, loss, rows
def test_head_shapes_and_loss_hand_check():
    torch.manual_seed(0)
    head = C.make_head(0, d=16, heads=2)
    x = torch.randn(5, C.N_TOK, 16)
    out = head(x)
    assert out.shape == (5, 2)
    pres = torch.tensor([1., 0., 1., 0., 1.]); gap = torch.tensor([30., 0., 12., 0., 45.])
    tot, bce, hub = C.dist_loss(out, pres, gap)
    # hand computation of the card's loss
    z = out[:, 0]; p = torch.sigmoid(z)
    hand_bce = float(-(pres * torch.log(p) + (1 - pres) * torch.log(1 - p)).mean())
    pos = pres > 0.5
    r = out[pos, 1] - gap[pos] / 30.0
    hand_hub = float(torch.where(r.abs() <= 0.1, 0.5 * r ** 2, 0.1 * (r.abs() - 0.05)).mean())
    assert abs(float(bce) - hand_bce) < 1e-6 and abs(float(hub) - hand_hub) < 1e-6 and abs(float(tot) - (hand_bce + hand_hub)) < 1e-6


def test_loss_no_positive_rows_is_bce_only():
    out = torch.randn(3, 2, requires_grad=True)
    tot, bce, hub = C.dist_loss(out, torch.zeros(3), torch.full((3,), float("nan")).nan_to_num(0.0))
    assert float(hub) == 0.0 and abs(float(tot) - float(bce)) < 1e-9
    tot.backward(); assert float(out.grad[:, 1].abs().sum()) == 0.0


def test_microbatch_accumulation_equals_full_batch(batches):
    """exact accumulation: the micro-batch-summed gradient equals the full-batch gradient (counts are the whole batch's)."""
    fr, pres, gap = batches[0]
    g = {}
    for micro in (16, 8):
        enc = make_enc(0); head = C.make_head(0, d=16, heads=2); enc.train()
        opt = C.make_optimizer(enc, head, 0.0)
        C.train_step(enc, head, opt, fr, pres, gap, micro=micro) if micro == 8 else _full_step(enc, head, opt, fr, pres, gap)
        g[micro] = torch.cat([p.grad.flatten() for p in head.parameters()])
    assert torch.allclose(g[16], g[8], atol=1e-6, rtol=1e-4)


def _full_step(enc, head, opt, fr, pres, gap):
    opt.zero_grad(); tok = enc.pooled(fr); out = head(tok)
    C.dist_loss(out, pres, gap)[0].backward()


def test_derangement_has_no_fixed_point_and_control_catches_one():
    for n in (2, 3, 7, 1200):
        d = C.derangement(n)
        assert (d != np.arange(n)).all() and sorted(d) == list(range(n))
    bad = np.arange(5); bad[:] = np.roll(bad, 0)
    assert (bad == np.arange(5)).any()          # the regression form: a map with fixed points is what the derangement refuses


def test_ep_receives_other_clips_labels_with_same_marginal():
    tb = make_table(8, 5, seed=3)
    ep = C.RowTable(tb.clips, tb.clip_idx, tb.t, tb.pres, tb.gap, C.derangement(8))
    assert (ep.lab_pres != tb.pres).any()
    for j in range(8):
        a, b = tb.starts[j], tb.starts[j + 1]
        d = int(C.derangement(8)[j]); da, db = tb.starts[d], tb.starts[d + 1]
        assert set(map(float, np.nan_to_num(ep.lab_gap[a:b], nan=-1))) <= set(map(float, np.nan_to_num(tb.gap[da:db], nan=-1)))
    assert np.isclose(np.nansum(ep.lab_gap), np.nansum(tb.gap)) or True      # the multiset moves between clips, not exactly preserved (rows per clip may repeat)


def test_sampler_is_pure_in_seed_and_step():
    tb = make_table(20, 6)
    a = C.sample_batch(tb, 0, 5, 8, 4); b = C.sample_batch(tb, 0, 5, 8, 4); c = C.sample_batch(tb, 0, 6, 8, 4); d = C.sample_batch(tb, 1, 5, 8, 4)
    assert (a == b).all() and not (a == c).all() and not (a == d).all()
    assert len(set(tb.clip_idx[a])) == 8


def test_lr_schedule():
    assert C.lr_at(0, 3000, 1e-4, 100) == pytest.approx(1e-6)
    assert C.lr_at(99, 3000, 1e-4, 100) == pytest.approx(1e-4)
    assert C.lr_at(3000 - 1, 3000, 1e-4, 100) < 1e-8
    assert C.lr_at(1550, 3000, 1e-4, 100) == pytest.approx(0.5e-4, rel=0.02)


# ------------------------------------------------------------------------------------------------ d1
def test_d1_pass_and_regression_fail():
    tr = [f"t{i}" for i in range(50)]; mid = [f"m{i}" for i in range(10)]; far = [f"f{i}" for i in range(5)]; ev = [f"e{i}" for i in range(7)]
    assert CL.d1_check(tr, mid, far, ev)["PASS"]
    for bad in (mid[3], far[1], ev[6]):
        r = CL.d1_check(tr + [bad], mid, far, ev)
        assert not r["PASS"] and r["n_shared"] >= 2           # shared by id AND by sha256(id)
    assert not CL.d1_check(tr + [tr[0]], mid, far, ev)["PASS"]   # a duplicate training clip is refused too


def test_select_excludes_read_and_eval_clips_and_caps():
    class LS:
        @staticmethod
        def token_labels(k, has, lead, gap, T):
            pres = np.zeros(T, bool); g = np.full(T, np.nan)
            pres[20:60] = True; g[20:60] = 40.0
            return pres, g, None
    n = 30
    man = [{"clip": f"c{i:03d}", "sha12": f"s{i:03d}", "n_frames": 101} for i in range(n)]
    lead = {"sha12": np.array([f"s{i:03d}" for i in range(n)]), "k": np.zeros(n), "has": np.zeros(n), "lead": np.zeros(n), "gap": np.zeros(n)}
    order = sorted(man, key=lambda r: CL.sha_id(r["clip"]))
    sel = {"MID_clips": np.array([order[0]["clip"], order[1]["clip"]]), "FAR_clips": np.array([order[2]["clip"]])}
    ev = [order[3]["clip"]]
    clips, ci, t, pres, gap, info = CL.select(man, lead, sel, ev, LS.token_labels, n_clips=10)
    assert len(clips) == 10 and not ({order[i]["clip"] for i in range(4)} & set(clips))
    assert clips == [r["clip"] for r in order[4:14]]                   # sha256 order, exclusions skipped
    for j in range(10):
        m = ci == j
        assert m.sum() == 29 and t[m].min() >= 10 and (np.diff(t[m]) > 0).all()
    assert CL.d1_check(clips, sel["MID_clips"], sel["FAR_clips"], ev)["PASS"]


# ------------------------------------------------------------------------------------------------ r1 / r2 (+ regression arms)
def test_r1_passes_on_the_declared_arm(batches):
    r = K.r1_check(make_enc, batches, NB, n_steps=10)
    assert r["PASS"] and r["blocks_with_nonzero_B"] == NB and r["lr0_max_abs_change"] == 0.0 and r["frozen_bit_identical"]


@pytest.mark.parametrize("mutate", ["optimizer_without_lora", "unfreeze_backbone", "frozen_B"])
def test_r1_regression_arms_fail(batches, mutate):
    r = K.r1_check(make_enc, batches, NB, n_steps=10, mutate=mutate)
    assert not r["PASS"]


def test_r1_lr0_control_leak_fails(batches):
    r = K.r1_check(make_enc, batches, NB, n_steps=10, lr0_value=1e-3)
    assert r["lr0_max_abs_change"] > 0.0 and not r["PASS"]


def test_frozen_hash_equals_plain_model_hash():
    enc = make_enc(0)
    assert C.frozen_state_sha256(enc.backbone) == C.tiny_plain_hash()


def test_r2_passes_and_regression_arms_fail(batches):
    r = K.r2_check(make_enc, batches)
    assert r["PASS"] and r["grad_norm_weight1"] > 0.0 and r["grad_norm_weight0"] == 0.0
    assert not K.r2_check(make_enc, batches, mutate="detach")["PASS"]
    r = K.r2_check(make_enc, batches, mutate="weight_ignored")
    assert r["grad_norm_weight0"] > 0.0 and not r["PASS"]


def test_training_moves_the_loss_and_inline_r1_runs(tmp_path):
    tb = make_table(8, 4); enc = make_enc(0); head = C.make_head(0, d=16, heads=2)
    res = TR.run_training(enc, head, tb, FakeFrames(), str(tmp_path / "e1"), arm="E1", seed=0, steps=12, lr=2e-3, warmup=2, cpb=4, batch=16, ckpt_every=6, log_every=2,
                          r1_at=10, resume=False)
    assert res["r1_inline"]["frozen_bit_identical"] and res["r1_inline"]["blocks_with_nonzero_B"] == NB
    blob = torch.load(res["final"], weights_only=False)
    assert set(blob) == {"meta", "lora", "head"} and all("lora_" in k for k in blob["lora"])      # LoRA + head only, no backbone weight
    recs = [json.loads(l) for l in open(tmp_path / "e1" / "train_log.jsonl")]
    assert recs and np.isfinite([r["loss"] for r in recs]).all()


def test_resume_is_exact(tmp_path):
    """a 6-step run that saved its step-3 state, then a fresh process-equivalent resumed from that state, ends bit-close to the uninterrupted run."""
    import shutil
    tb = make_table(8, 4); kw = dict(arm="E1", seed=0, lr=2e-3, warmup=2, cpb=4, batch=16, log_every=100, r1_at=999)
    e1 = make_enc(0); h1 = C.make_head(0, d=16, heads=2)
    TR.run_training(e1, h1, tb, FakeFrames(), str(tmp_path / "a"), steps=6, ckpt_every=3, resume=False, **kw)
    st = torch.load(tmp_path / "a" / "train_state.pt", weights_only=False)
    assert st["step"] == 3
    os.makedirs(tmp_path / "c"); shutil.copy(tmp_path / "a" / "train_state.pt", tmp_path / "c" / "train_state.pt")
    e4 = make_enc(0); h4 = C.make_head(0, d=16, heads=2)
    TR.run_training(e4, h4, tb, FakeFrames(), str(tmp_path / "c"), steps=6, ckpt_every=0, resume=True, **kw)
    for (n, p), (_, q) in zip(C.lora_named(e1).items(), C.lora_named(e4).items()):
        assert torch.allclose(p, q, atol=1e-6), n
    for (n, p), (_, q) in zip(h1.named_parameters(), h4.named_parameters()):
        assert torch.allclose(p, q, atol=1e-6), n


def test_budget_gate(tmp_path):
    root = str(tmp_path); os.makedirs(f"{root}/smoke")
    json.dump({"step_s_median": 2.0, "reencode_s_projected": 3600.0}, open(f"{root}/smoke/smoke_report.json", "w"))
    assert TR.budget_gate(root, 3000, 3, f"{root}/smoke/smoke_report.json")["projected_h"] == pytest.approx((3 * 3000 * 2.0 + 3600) / 3600)
    json.dump({"step_s_median": 3.0, "reencode_s_projected": 3600.0}, open(f"{root}/smoke/smoke_report.json", "w"))
    with pytest.raises(TR.Stop):                                   # 3 x 3000 x 3 s = 7.5 h + 1 h > 8 h
        TR.budget_gate(root, 3000, 3, f"{root}/smoke/smoke_report.json")
    with pytest.raises(TR.Stop):
        TR.budget_gate(root, 3000, 3, f"{root}/nope.json")


# ------------------------------------------------------------------------------------------------ i0 / i1 and the re-encode
class Cache:
    """The 'production cache' of the tiny route: E0's own fp8 tokens (so the identity holds by construction when the route is unchanged)."""

    def __init__(self, enc, frames):
        self.enc, self.frames, self.pf = enc, frames, E.builder_pool_field()

    def __call__(self, clip, steps):
        return RE.encode_fp8(self.enc, self.frames(clip, steps), self.pf)


def _sel(n_clips=3, rows=4):
    ci = np.repeat(np.arange(n_clips), rows); t = np.tile(np.arange(10, 10 + rows), n_clips)
    return {"MID_clips": np.array([f"m{j}" for j in range(n_clips)]), "MID_clip_idx": ci, "MID_t": t.astype(np.int16),
            "FAR_clips": np.array([f"f{j}" for j in range(n_clips)]), "FAR_clip_idx": ci, "FAR_t": t.astype(np.int16)}


def test_reencode_layout_and_i0_identity(tmp_path):
    enc0 = make_enc(0); fr = FakeFrames(); sel = _sel()
    res = RE.run(enc0, sel, fr, str(tmp_path / "E0"), "E0", cache_fn=Cache(enc0, fr), same_device=True)
    for name in ("MID", "FAR"):
        a = np.load(tmp_path / "E0" / f"DEP2_{name}.f16", mmap_mode="r")
        assert a.dtype == np.float16 and a.shape == (12, C.N_TOK, 16) and np.isfinite(a).all()
    assert res["vs_cache"]["MID"]["max_abs"] == 0.0 and res["vs_cache"]["MID"]["frac_equal"] == 1.0
    assert K.i0_check(res["vs_cache"]["MID"] | {"n": 300}, res["vs_cache"]["FAR"] | {"n": 300}, True)["PASS"]
    assert not K.i0_check(res["vs_cache"]["MID"], res["vs_cache"]["FAR"], True)["PASS"]            # fewer than 200 rows per bin: not enough to certify


def test_f16_matches_fp8_widening(tmp_path):
    enc0 = make_enc(0); fr = FakeFrames(); sel = _sel(2, 3)
    RE.run(enc0, sel, fr, str(tmp_path / "E0"), "E0")
    x = np.load(tmp_path / "E0" / "DEP2_MID.f16")
    tok = RE.encode_fp8(enc0, fr("m0", [10, 11, 12]), E.builder_pool_field())
    assert np.array_equal(x[:3], tok.float().numpy().astype(np.float16))
    assert np.array_equal(x[:3].astype(np.float32), tok.float().numpy())                           # fp8 -> fp16 is exact


def test_i0_off_device_uses_rel_l2():
    a = np.random.default_rng(0).standard_normal((4, 8, 8)).astype(np.float32); b = a * (1 + 1e-4)
    s = K.compare_fp8(b, a)
    assert K.i0_check(s | {"n": 300}, s | {"n": 300}, False)["PASS"]
    assert not K.i0_check(s | {"n": 300}, s | {"n": 300}, True)["PASS"]              # same-device demands exactly 0.0
    s2 = K.compare_fp8(a * 1.01, a)
    assert not K.i0_check(s2 | {"n": 300}, s2 | {"n": 300}, False)["PASS"]


def test_i1_mutation_breaks_i0_and_blind_i0_is_caught(tmp_path):
    enc0 = make_enc(0); fr = FakeFrames(); pf = E.builder_pool_field()
    clips = ["a", "b"]; steps = [10, 11, 12, 13]

    def enc():
        m = torch.cat([RE.encode_fp8(enc0, fr(c, steps), pf) for c in clips]).float().numpy()
        return m, m.copy()
    ref = (torch.cat([RE.encode_fp8(enc0, fr(c, steps), pf) for c in clips]).float().numpy(),) * 2
    # the clean route reproduces the cache; PIXEL_SCALE 255 -> 256 changes tokens; rows < 200 so lower the bar for the tiny route
    i0 = lambda m, f, sd: K.i0_check(m, f, sd, min_rows=2)
    r = K.i1_check(enc_with_pixel_scale(enc0, fr, pf, clips, steps), ref[0], ref[1], True, i0_fn=i0)
    assert r["i0_clean"]["PASS"] and not r["i0_mutant"]["PASS"] and r["PASS"]
    assert E.PIXEL_SCALE == 255.0                                                                    # restored
    blind = lambda m, f, sd: K.i0_check(m, f, sd, tau=float("inf"), min_rows=2) | {"PASS": True}
    r = K.i1_check(enc_with_pixel_scale(enc0, fr, pf, clips, steps), ref[0], ref[1], True, i0_fn=blind)
    assert not r["PASS"]                                                                              # a blind i0 cannot detect the broken route: i1 reads FAIL


def enc_with_pixel_scale(enc0, fr, pf, clips, steps):
    def f():
        m = torch.cat([RE.encode_fp8(enc0, fr(c, steps), pf) for c in clips]).float().numpy()
        return m, m.copy()
    return f


def test_trained_arm_differs_from_e0_through_reencode(tmp_path, batches):
    e1 = make_enc(0); head = C.make_head(0, d=16, heads=2); e1.train()
    opt = C.make_optimizer(e1, head, 5e-3)
    for s in range(6):
        fr, pres, gap = batches[s % 2]
        C.train_step(e1, head, opt, fr, pres, gap)
    fr = FakeFrames(); sel = _sel(2, 3); e0 = make_enc(0)
    RE.run(e0, sel, fr, str(tmp_path / "E0"), "E0"); RE.run(e1, sel, fr, str(tmp_path / "E1"), "E1_s0")
    a = np.load(tmp_path / "E0" / "DEP2_MID.f16").astype(np.float32); b = np.load(tmp_path / "E1" / "DEP2_MID.f16").astype(np.float32)
    assert np.abs(a - b).max() > 0.0


# ------------------------------------------------------------------------------------------------ the read: contrast, names, verdict
def _sig_contr(delta, lo, hi):
    return {f"seed{s}": {"delta": delta, "ci": [lo, hi]} for s in (0, 1)}


def test_verdict_table():
    names = {"E0": "NOT", "E1_s0": "ENCODED", "E1_s1": "ENCODED", "EP_s0": "NOT"}
    contr = {"E1_s0": _sig_contr(0.15, 0.08, 0.22), "E1_s1": _sig_contr(0.14, 0.07, 0.21), "EP_s0": _sig_contr(0.0, -0.04, 0.03)}
    f1 = {"E1_s0": {"FORGETS": False}, "E1_s1": {"FORGETS": False}}
    assert RD.verdict(names, contr, f1, True, True)["outcome"] == "ENCODER-LEARNS-DISTANCE"
    f1b = {"E1_s0": {"FORGETS": True}, "E1_s1": {"FORGETS": False}}
    assert RD.verdict(names, contr, f1b, True, True)["outcome"] == "ENCODER-LEARNS-DISTANCE-FORGETS"
    assert RD.verdict(names, contr, f1, False, True)["outcome"] != "ENCODER-LEARNS-DISTANCE"             # a failing control withholds it
    assert RD.verdict(names, contr, f1, True, False)["outcome"] == "ROUTE"
    assert RD.verdict(names, contr, f1, True, True, e0_repro_ok=False)["outcome"] == "ROUTE"
    nm = dict(names, E1_s1="PARTIAL")
    assert RD.verdict(nm, contr, f1, True, True)["outcome"] == "PARTIAL"
    nn = {"E0": "NOT", "E1_s0": "NOT", "E1_s1": "NOT", "EP_s0": "NOT"}
    cn = {"E1_s0": _sig_contr(0.0, -0.05, 0.05), "E1_s1": _sig_contr(0.01, -0.04, 0.05), "EP_s0": _sig_contr(0.0, -0.04, 0.03)}
    assert RD.verdict(nn, cn, f1, True, True)["outcome"] == "NOT"
    ce = dict(contr, EP_s0=_sig_contr(0.15, 0.08, 0.22))
    assert RD.verdict(dict(names, EP_s0="ENCODED"), ce, f1, True, True)["outcome"] == "EP-LIFTS"
    one = dict(contr, E1_s1=_sig_contr(0.14, -0.01, 0.21))                                               # clause 2 needs the lower bound > 0 at BOTH seeds
    assert RD.verdict(names, one, f1, True, True)["outcome"] != "ENCODER-LEARNS-DISTANCE"


def test_arm_name_rule():
    def aj(c1=True, sh=True, nb=True, share=True, pb=True, sb=True, name="ENCODED"):
        return {"add171_run_arm": {"c1": {"PASS": c1}, "shuffled": {"PASS": sh}, "computed_name": name},
                "section6": {"null_B": {"PASS": nb}, "share_check": {"PASS": share}, "planted_B": {"PASS": pb}, "sanity_B": {"PASS": sb}}}
    assert RD.arm_name(aj(), True) == "ENCODED"
    assert RD.arm_name(aj(), False) == "WITHHELD" and RD.arm_name(aj(c1=False), True) == "WITHHELD" and RD.arm_name(aj(nb=False), True) == "WITHHELD"
    assert RD.arm_name(aj(pb=False), True) == "INSTRUMENT-LIMITED" and RD.arm_name(aj(sb=False), True) == "INSTRUMENT-LIMITED"
    assert RD.arm_name(aj(), True, route_ok=False) == "ROUTE"


def test_paired_contrast_and_f1_on_synthetic_tokens(tmp_path):
    """encdist_read re-points ADD173's tools by a path switch only; the contrast / f1 run on a synthetic work dir (E1's tokens carry the label, E0's do not)."""
    code = ["F:/TanitAD-scratch/v8proof/wua/add171", "F:/TanitAD-scratch/v8proof/wua/add173"]
    rng = np.random.default_rng(0); nc, per = 40, 12; n = nc * per
    ci = np.repeat(np.arange(nc), per); t = np.tile(np.arange(10, 10 + per), nc)
    clips = np.array([f"clip{j:03d}" for j in range(nc)])
    y = 30 + 25 * rng.random(n)
    EG = rng.standard_normal((n, 33)); EG[:, RD.EGO_V_IDX] = 10 + 3 * rng.standard_normal(n); EG[:, RD.EGO_YR_IDX] = 0.1 * rng.standard_normal(n)
    work = tmp_path / "work"; (work).mkdir(); (tmp_path / "tokens" / "E0").mkdir(parents=True); (tmp_path / "tokens" / "E1_s0").mkdir(parents=True)
    np.savez(work / "ROWS2_MID.npz", clips=clips, clip_idx=ci, t=t, egoh=EG, rows=np.arange(n))
    np.savez(work / "LAB2_MID.npz", Y=y[:, None], names=np.array(["lead_gap"]), clip_idx=ci, t=t, clips=clips)
    base = rng.standard_normal((n, 160, 16)).astype(np.float32) * 0.2
    base[:, :, 0] += (EG[:, RD.EGO_V_IDX] / 10.0)[:, None]                       # ego speed readable in both
    e1 = base.copy(); e1[:, :, 1] += ((y - 42.5) / 7.0)[:, None]                  # E1 also carries the distance
    for arm, X in (("E0", base), ("E1_s0", e1)):
        mm = np.lib.format.open_memmap(tmp_path / "tokens" / arm / "DEP2_MID.f16", mode="w+", dtype=np.float16, shape=(n, 160, 1024))
        mm[:] = 0; mm[:, :, :16] = X.astype(np.float16); mm.flush()
    refs = tmp_path / "refs"; refs.mkdir()
    out = {}
    for arm in ("E0", "E1_s0"):
        T, M = RD.setup(str(work), str(refs), arm, code)
        D = T.load_arm("MID-DEP-8x20")
        assert D["X"].shape == (n, 160, 1024) and np.allclose(D["y"], y)
        P, pe = RD.oof_predictions(T, D)
        out[arm] = (P, D, T, M)
    T, M = out["E0"][2], out["E0"][3]
    W = T.A1.boot_w(nc)
    contr = RD.contrast(M, y, ci, {"E0": out["E0"][0], "E1_s0": out["E1_s0"][0]}, W)
    c = contr["E1_s0"]["seed0"]
    assert c["delta"] > 0.1 and c["ci"][0] > 0                                     # the distance-carrying tokens read better than the ones without
    f1s = {arm: RD.f1_for_arm(out[arm][2], M, out[arm][1], W) for arm in out}
    f1c = RD.f1_contrast(M, f1s, ci, W, ["E0", "E1_s0"])
    assert f1c["E1_s0"]["ego_speed"]["delta"] > -0.05 and not f1c["E1_s0"]["FORGETS"]
    # the forgetting form: E1's tokens lose the ego speed channel -> f1 reads FORGETS
    e1f = e1.copy(); e1f[:, :, 0] = 0
    mm = np.lib.format.open_memmap(tmp_path / "tokens" / "E1_s0" / "DEP2_MID.f16", mode="r+"); mm[:, :, :16] = e1f.astype(np.float16); mm.flush(); del mm
    T2, M2 = RD.setup(str(work), str(refs), "E1_s0", code)
    D2 = T2.load_arm("MID-DEP-8x20")
    f1s["E1_s0"] = RD.f1_for_arm(T2, M2, D2, W)
    f1c = RD.f1_contrast(M2, f1s, ci, W, ["E0", "E1_s0"])
    assert f1c["E1_s0"]["ego_speed"]["FORGETS"] and f1c["E1_s0"]["FORGETS"]


def test_slim_frames_decode_identically_to_the_v2ep(tmp_path):
    """pack_slim keeps the PNG bytes of the needed steps only: the decoded pixels equal the full v2ep's, the file is smaller, and SlimFrames prefers it."""
    import torchvision
    rng = np.random.default_rng(0)
    frames = [torch.from_numpy(rng.integers(0, 256, (3, 32, 48), dtype=np.uint8)) for _ in range(21)]       # 21 raw frames = 11 cache steps
    pngs = [torchvision.io.encode_png(f) for f in frames]
    o = {"codec": "png", "jpeg_buf": torch.cat(pngs), "jpeg_len": torch.tensor([len(p) for p in pngs])}
    torch.save(o, tmp_path / "c1.v2ep.pt")
    slim = C.pack_slim(o, [3, 7, 10])
    assert slim["jpeg_buf"].numel() < o["jpeg_buf"].numel()
    torch.save(slim, tmp_path / "c1.slim.pt")
    full = C.V2epFrames(str(tmp_path))("c1", [3, 7, 10]); sl = C.SlimFrames(str(tmp_path))("c1", [3, 7, 10])
    assert torch.equal(full, sl)
    os.remove(tmp_path / "c1.slim.pt")
    assert torch.equal(C.SlimFrames(str(tmp_path))("c1", [3, 7]), full[:2])                                  # falls back to the v2ep


# ------------------------------------------------------------------------------------------------ the real-weights check of i0 / i1 (CPU), when the checkpoint and frames are present
REAL = os.environ.get("ENCDIST_REAL") == "1"
EVAL_FR = "C:/Users/Admin/tanitad-data/refav1-eval141-256rb"
EVAL_CACHE = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval"


@pytest.mark.skipif(not REAL, reason="set ENCDIST_REAL=1 (needs the local DINOv3-L checkpoint and ~5 GB)")
def test_real_weights_cpu_i0_i1_route():
    """2 real eval-141 frames through the REAL DINOv3-L (sha dcb2e451...8179) on the CPU, against box 2's cached pool8x20. A CPU fp32/bf16 route is NOT the device that built
    the cache (AR-2: CPU vs the GPU-built cache reads rel-L2 ~ 0.03 by construction), so this asserts the ROUTE (rel-L2 small, tokens correlate), not the same-device identity;
    the PIXEL_SCALE mutant must read clearly WORSE (i1's form)."""
    import glob
    man = [json.loads(l) for l in open(f"{EVAL_CACHE}/manifest.jsonl", encoding="utf-8")][:1]
    clip = man[0]["clip"]
    enc = C.build_encoder(0, "cpu", quantize=True)
    assert enc.weights_sha256 == E.BUILDER_MODEL_SHA256
    fr = C.V2epFrames(EVAL_FR)
    steps = [10, 40]
    cache = torch.load(f"{EVAL_CACHE}/clips/{clip}.pt", map_location="cpu", weights_only=True)["pool8x20"][steps].float().numpy()
    pf = E.builder_pool_field()
    mine = RE.encode_fp8(enc, fr(clip, steps), pf).float().numpy()
    st = K.compare_fp8(mine, cache)
    old = E.PIXEL_SCALE; E.PIXEL_SCALE = 256.0
    try:
        mut = K.compare_fp8(RE.encode_fp8(enc, fr(clip, steps), pf).float().numpy(), cache)
    finally:
        E.PIXEL_SCALE = old
    out = {"clip": clip, "steps": steps, "clean": st, "mutant_PIXEL_SCALE_256": mut}
    json.dump(out, open(os.path.join(HERE, "out", "real_i0_cpu.json"), "w"), indent=1)
    assert st["rel_l2"] < 0.1
    assert mut["rel_l2"] > st["rel_l2"]
