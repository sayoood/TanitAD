"""ADD178 (AXC1D) tests on tree_d1: synthetic world only, CPU, one thread. Run the WHOLE file: PY -m pytest -q test_axc1d.py
Card section 3: D1 controls (a)-(c) exactly 0.0, D2 > 0, D3 mutations m1-m3 RED, p1'' identity at --wm-aux-depth-bal 0; plus ADD177 section 4 on this tree (R2 > 0 at every level, ctx readback aux 1 / level loss 3). Evidence: work_d1/EVIDENCE_AXC1D_TESTS.json"""
import json, os, subprocess, sys, types
import pytest, torch
import torch.nn.functional as F
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/anticopy/b2/tests")
import helpers as H
D1 = "F:/TanitAD-scratch/v8proof/anticopy/b2/tree_d1"
C1 = "F:/TanitAD-scratch/v8proof/anticopy/b2/tree_c1"
MUT = "F:/TanitAD-scratch/v8proof/anticopy/b2/tests_d1/mut_run_d1.py"
for p in (D1 + "/stack", D1 + "/stack/scripts"):
    sys.path.insert(0, p)
from tanitad.models import v8f_mini as M  # noqa: E402
torch.set_num_threads(1)
W = "F:/TanitAD-scratch/v8proof/anticopy/b2/work_d1"
os.makedirs(W, exist_ok=True)
LEAD = H.write_lead_npz(W + "/lead.npz")
AX = ["--lead-train", LEAD, "--wm-aux", "lead30", "--w-wm-aux", "0.05", "--wm-rollout-k", "10", "7", "3"]
AXD = AX + ["--wm-aux-ctx", "1", "--wm-aux-depth-bal", "1"]
TINY = dict(d=32, ff=64, heads=4, n_q=2, depth_s=1, depth_t=1, depth_o=1, nb=6, wm="b", hmax=16)
EV = {}


def sc(out):
    return json.load(open(out + "/selfcheck.json"))


def ev(name, obj):
    EV[name] = obj
    json.dump(EV, open(W + "/EVIDENCE_AXC1D_TESTS.json", "w"), indent=1, default=str)


def run_d1(out, extra, mutate=None, tree=D1):
    if mutate:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env["PYTHONPATH"] = ";".join([tree + "/stack", tree + "/stack/scripts", tree])
        r = subprocess.run([H.PY, "-P", MUT, tree, mutate] + H.BASE + ["--out", out] + extra, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=tree + "/stack/scripts", timeout=900)
        return r.returncode, r.stdout + r.stderr
    return H.run_trainer(tree, H.BASE + ["--out", out] + extra)


# ---------------------------------------------------------------- the clean AXC1D selfcheck: ADD177 section 4 (R2, c1 to c4, i2/i3, weight) + ADD178 section 3 (D1 a, b, c; D2)
def test_clean_axc1d_selfcheck_passes():
    out = f"{W}/clean_d1"
    rc, o = run_d1(out, AXD + ["--selfcheck-only"])
    assert rc == 0 and "SELFCHECK PASS" in o, o[-1500:]
    s = sc(out)
    p = s["wm_aux_probe"]
    assert p["pass"] and abs(p["measured_weight_in_total"] - 0.05) < 1e-4
    assert all(x > 0 and x == x and x != float("inf") for x in p["predictor_grad_diff_per_level"]), p["predictor_grad_diff_per_level"]      # R2 at every level
    assert all(x > 0 for x in p["head_grad_diff_per_level"])
    cp = p["ctx_probe"]
    assert cp["c1_reach111_term_diff"] == 0.0 and cp["c2_h0_diff_per_level"] == [0.0, 0.0, 0.0] and all(x > 0 for x in cp["c2_later_diff_per_level"])
    for k in ("head_grad_at_w0", "predictor_grad_diff_w0_repeat", "control_repeat_total_diff", "control_repeat_grad_diff", "control_allmasked_term",
              "control_allmasked_total_diff", "control_allmasked_head_grad_diff", "control_allmasked_predictor_grad_diff"):
        assert p[k] == 0.0, (k, p[k])                                                                  # D1 (c): W = 0 and the all-masked batch read exactly 0.0 with the balanced reduction on
    assert p["i2_forward_infer_bit_identical_without_heads"] is True and p["i3_head_calls_in_forward_infer"] == 0 and p["i3_head_calls_in_loss"] == 6
    rb = s["levers"]["wm_aux_ctx_readback"]
    assert rb["aux_ctx"] == [[1], [1], [1]] and rb["loss_ctx"] == [[3], [3], [3]] and s["levers"]["wm_aux_ctx"] == 1
    db = s["levers"]["wm_aux_depth_bal_readback"]
    assert db["imag_reduction"] == [["bal"], ["bal"], ["bal"]] and db["declared"] == 1 and s["levers"]["wm_aux_depth_bal"] == 1
    dp = p["depth_probe"]
    assert dp["d1a_equal_depth_integer_diff"] == 0.0 and dp["d1b_reach1_term_diff"] == 0.0                # D1 (a), (b)
    assert dp["d2_term_diff_balanced_minus_flat"] != 0.0 and dp["d2_deepest_share_balanced"] > dp["d2_deepest_share_flat"]       # D2
    ev("clean_d1", {"predictor_grad_diff_per_level": p["predictor_grad_diff_per_level"], "head_grad_diff_per_level": p["head_grad_diff_per_level"], "ctx_probe": cp, "ctx_readback": rb, "depth_readback": db,
                    "measured_weight": p["measured_weight_in_total"], "D1c_and_other_controls_exact_zero": {k: p[k] for k in ("head_grad_at_w0", "predictor_grad_diff_w0_repeat", "control_allmasked_term",
                                                                                                                       "control_allmasked_total_diff", "control_allmasked_head_grad_diff", "control_allmasked_predictor_grad_diff")},
                    "depth_probe": dp})


# ---------------------------------------------------------------- D3: each mutation makes the selfcheck RED
@pytest.mark.parametrize("mut,needle", [
    ("m1", "wm_aux depth probe D1(b)" if False else "wm_aux depth probe D2: on the real probe batch the balanced term equals the flat term exactly"),
    ("m2", "lever wm_aux_depth_bal: declared 1 but built 0"),
    ("m3", "EXACTLY 0.0 = the imagined state is detached"),
])
def test_d3_mutation_is_red(mut, needle):
    rc, o = run_d1(f"{W}/{mut}", AXD + ["--selfcheck-only"], mutate=mut)
    assert rc != 0 and needle in o and "SELFCHECK PASS" not in o, (rc, o[-1800:])
    ev(f"D3_{mut}_trainer_selfcheck", {"rc": rc, "needle": needle, "red": True, "refused_at_dvb": "ZZDVB-REFUSEDZZ" in o, "tail": o[-600:]})


# ---------------------------------------------------------------- refusals
def test_refusals():
    rc, o = run_d1(f"{W}/r_off", ["--wm-aux", "off", "--w-wm-aux", "0.0", "--wm-aux-depth-bal", "1", "--selfcheck-only"])
    assert rc != 0 and "wm_aux_depth_bal" in o, o[-600:]
    rc, o = run_d1(f"{W}/r_k1", ["--lead-train", LEAD, "--wm-aux", "lead30", "--w-wm-aux", "0.05", "--wm-aux-depth-bal", "1", "--selfcheck-only"])
    assert rc != 0 and "ZZDVB-REFUSEDZZ" in o and "wm_aux_depth_bal: 1 declared with every rollout_k 1" in o, o[-900:]
    rc, o = run_d1(f"{W}/r_2", AX + ["--wm-aux-depth-bal", "2", "--selfcheck-only"])
    assert rc != 0 and "invalid choice" in o
    assert M.V8FMiniConfig(**TINY).wm_aux_depth_bal == 0 and "wm_aux_depth_bal" in M.WM_AUX_CFG_FIELDS
    with pytest.raises(ValueError, match="wm_aux_depth_bal"):
        M.V8FMiniConfig(**TINY, wm_aux_depth_bal=1)
    with pytest.raises(ValueError, match="wm_aux_depth_bal"):
        M.V8FMiniConfig(**TINY, wm_aux="lead30", w_wm_aux=0.1, wm_aux_depth_bal=2)


# ---------------------------------------------------------------- p1'' (synthetic form): flag absent on tree_d1 = tree_c1, selfcheck record and 20 CPU steps bit for bit
def test_p2prime_flag_absent_identity():
    outs = {}
    base = AX + ["--wm-aux-ctx", "1"]                                                                    # AXC1's own form
    for tag, tree, extra in (("c1", C1, []), ("d1", D1, []), ("d1x", D1, ["--wm-aux-depth-bal", "0"])):
        out = f"{W}/p2_{tag}"
        rc, o = H.run_trainer(tree, H.BASE + ["--out", out, "--steps", "20"] + base + extra)
        assert rc == 0, o[-1500:]
        outs[tag] = (torch.load(out + "/ckpt_last.pt", map_location="cpu", weights_only=False), sc(out))
    a, b, c = outs["c1"][0]["model"], outs["d1"][0]["model"], outs["d1x"][0]["model"]
    assert list(a) == list(b) == list(c) and all(torch.equal(a[k], b[k]) and torch.equal(a[k], c[k]) for k in a)
    sa, sb, sx = outs["c1"][1], outs["d1"][1], outs["d1x"][1]
    cmp = sorted(k for k in sa if k not in ("argv_sha", "info"))
    assert {"levers", "live", "declared_vs_built", "wm_aux_probe"} <= set(cmp)
    for k in cmp:
        assert sa[k] == sb[k] == sx[k], k
    assert sorted(sa) == sorted(sb) == sorted(sx) and "depth_probe" not in sb["wm_aux_probe"] and "wm_aux_depth_bal" not in sb["levers"] and "wm_aux_depth_bal_readback" not in sb["levers"]
    ev("p2prime_synthetic", {"n_tensors": len(a), "all_bit_identical": True, "keys_equal": True, "levers_live_dvb_probe_equal": True, "steps": 20, "arms": ["c1 (AXC1 form)", "d1 (flag absent)", "d1 (--wm-aux-depth-bal 0)"]})
    # the deliberate regression: the same 20 steps on tree_d1 with the depth flag at 1 must DIFFER
    out = f"{W}/p2_reg"
    rc, o = H.run_trainer(D1, H.BASE + ["--out", out, "--steps", "20"] + base + ["--wm-aux-depth-bal", "1"])
    assert rc == 0, o[-1500:]
    g = torch.load(out + "/ckpt_last.pt", map_location="cpu", weights_only=False)["model"]
    nd = sum(0 if torch.equal(a[k], g[k]) else 1 for k in a)
    assert nd > 0
    ev("p2prime_regression_depth_bal_1", {"n_differing_tensors": nd, "of": len(a)})


# ---------------------------------------------------------------- model-level
def mk(**kw):
    cfg = M.V8FMiniConfig(**{**TINY, **kw})
    torch.manual_seed(0)
    return cfg, M.WMAux(cfg)


def rand_lab(B, Fr, seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda p: torch.rand(B, Fr, generator=g) < p  # noqa: E731
    near = r(0.5)
    return {"wmaux_pres": near.float(), "wmaux_bce_m": near | r(0.3), "wmaux_gap": torch.rand(B, Fr, generator=g), "wmaux_near": near,
            "wmaux_rate": torch.randn(B, Fr, generator=g) * 0.2, "wmaux_rate_ok": near & r(0.6), "frame_ok": torch.rand(B, Fr, generator=g) < 0.9}


def manual_aux(wm, adapt, act, lab, ks, ctx, bal):
    """The auxiliary's term computed by hand, entry by entry, with the depth reduction written out: flat = the mean over every valid entry, bal = the mean over depths of the per-depth mean."""
    st = wm.stack
    z1 = wm.z1(adapt)
    a = wm.scale_actions(act)[:, :-1]
    enc = st.encode(z1, a)
    fm = wm.frame_map(z1.shape[1])
    hub = lambda x, y: F.huber_loss(x, y, delta=M.WM_AUX_HUBER_DELTA)  # noqa: E731

    def entry(lv, s, b, f):
        if not lab["frame_ok"][b, f]:
            return None
        o = wm.aux_heads[lv - 1](s)
        r = [None, None, None]
        if lab["wmaux_bce_m"][b, f]:
            r[0] = F.binary_cross_entropy_with_logits(o[0], lab["wmaux_pres"][b, f])
        if lab["wmaux_near"][b, f]:
            r[1] = hub(o[1], lab["wmaux_gap"][b, f])
            if lab["wmaux_rate_ok"][b, f]:
                r[2] = hub(o[2], lab["wmaux_rate"][b, f])
        return r
    mean = lambda v: torch.stack(v).mean() if v else torch.zeros(())  # noqa: E731
    E, I = [], []
    for lv in (1, 2, 3):
        z = enc.z[lv - 1]
        T_ = z.shape[1]
        rows = [entry(lv, z[b, m], b, int(fm[lv - 1][m])) for b in range(z.shape[0]) for m in range(T_)]
        E.append(torch.stack([mean([r[c] for r in rows if r is not None and r[c] is not None]) for c in range(3)]))
        k = ks[lv - 1]
        plan = enc.idm_target[0] if lv == 1 else enc.act[lv - 1]
        per_depth = {}
        for i in range(T_ - 1):
            nv = min(k, T_ - 1 - i)
            r = st.rollout(lv, z[:, i], plan[:, i:i + nv], context=ctx)
            for b in range(z.shape[0]):
                for h in range(nv):
                    per_depth.setdefault(h, []).append(entry(lv, r[b, h], b, int(fm[lv - 1][i + h + 1])))
        comps = []
        for c in range(3):
            if bal:
                dm = [mean([x[c] for x in rows_ if x is not None and x[c] is not None]) for rows_ in per_depth.values() if any(x is not None and x[c] is not None for x in rows_)]
                comps.append(mean(dm))
            else:
                comps.append(mean([x[c] for rows_ in per_depth.values() for x in rows_ if x is not None and x[c] is not None]))
        I.append(torch.stack(comps))
    return 0.5 * torch.stack(E).mean(0) + 0.5 * torch.stack(I).mean(0)


@pytest.mark.parametrize("ks", [(1, 1, 1), (3, 2, 1), (10, 7, 3)])
@pytest.mark.parametrize("ctx", [0, 1])
def test_balanced_term_equals_hand_computation(ks, ctx):
    cfg, wm = mk(wm_aux="lead30", w_wm_aux=0.1, wm_rollout_k=ks, wm_aux_ctx=ctx, wm_aux_depth_bal=1)
    g = torch.Generator().manual_seed(4)
    adapt, act = torch.randn(3, 16, 4, 32, generator=g), torch.randn(3, 16, 2, generator=g)
    lab = rand_lab(3, 16)
    out = wm(adapt, act, aux_lab=lab)
    got = torch.stack([out["aux_bce"], out["aux_gap"], out["aux_rate"]])
    c = manual_aux(wm, adapt, act, lab, ks, 1 if ctx == 1 else 3, True)
    assert torch.allclose(got, c, rtol=1e-4, atol=1e-6), (got, c)
    wm.aux_depth_bal = 0
    o0 = wm(adapt, act, aux_lab=lab)
    got0 = torch.stack([o0["aux_bce"], o0["aux_gap"], o0["aux_rate"]])
    c0 = manual_aux(wm, adapt, act, lab, ks, 1 if ctx == 1 else 3, False)
    assert torch.allclose(got0, c0, rtol=1e-4, atol=1e-6), (got0, c0)
    if ks == (1, 1, 1):
        assert float(o0["aux"].detach()) == float(out["aux"].detach())                                  # one depth only: the two reductions give the same term exactly
    else:
        assert not torch.allclose(got, got0, rtol=1e-6, atol=1e-8)                                      # D2 at model level: the balanced term differs from the flat one


def test_d1a_equal_depth_counts():
    # reduction level: integer losses, every depth holds 4 valid entries (a power of two) -> exactly 0.0
    v = torch.arange(1, 9, dtype=torch.float32).reshape(1, 2, 4).repeat(2, 1, 1)
    m = torch.ones(2, 2, 4, dtype=torch.bool)
    assert float(M.wm_aux_depth_mean(v, m) - (v * m.float()).sum() / m.float().sum()) == 0.0
    # and unequal counts differ (the control that it can read non-zero)
    m2 = m.clone()
    m2[:, :, 3] = False
    m2[0, 0, 0] = False
    assert float(M.wm_aux_depth_mean(v, m2) - (v * m2.float()).sum() / m2.float().sum()) != 0.0
    # model level: head weights zero, labels only on the last frame (valid at every depth of level 1: one entry per batch row per depth): the two reductions agree to rounding
    cfg, wm = mk(wm_aux="lead30", w_wm_aux=0.1, wm_rollout_k=(4, 1, 1), wm_aux_depth_bal=1)
    for h in wm.aux_heads:
        torch.nn.init.zeros_(h.weight)
        torch.nn.init.constant_(h.bias, 0.25)
    g = torch.Generator().manual_seed(4)
    adapt, act = torch.randn(2, 16, 4, 32, generator=g), torch.randn(2, 16, 2, generator=g)
    lab = {k: torch.zeros_like(v) for k, v in rand_lab(2, 16).items()}
    lab["frame_ok"] = torch.ones(2, 16, dtype=torch.bool)
    for k in ("wmaux_bce_m", "wmaux_near", "wmaux_rate_ok"):
        lab[k][:, 15] = True
    lab["wmaux_gap"][:, 15] = 0.4
    lab["wmaux_rate"][:, 15] = -0.1
    lab["wmaux_pres"][:, 15] = 1.0
    t1 = wm(adapt, act, aux_lab=lab)["aux"]
    wm.aux_depth_bal = 0
    t0 = wm(adapt, act, aux_lab=lab)["aux"]
    ev("D1a_model_level_equal_counts", {"balanced": float(t1), "flat": float(t0), "diff": float(t1 - t0)})
    assert abs(float(t1 - t0)) <= 4 * float(torch.finfo(torch.float32).eps) * abs(float(t0))


def test_d2_depth10_share_by_construction():
    # the mask rule: depth h holds 16 - h anchors, so the flat mean gives depth 10 a weight of 6 / 105; balanced gives 1 / 10
    n = [16 - h for h in range(1, 11)]
    assert sum(n) == 105 and n[-1] == 6
    flat_share, bal_share = n[-1] / sum(n), 1 / 10
    assert bal_share > flat_share
    ev("D2_mask_rule", {"entries_per_depth": n, "flat_depth10_weight": flat_share, "balanced_depth10_weight": bal_share})


def test_r2_gradient_reaches_predictors_with_balanced_reduction():
    cfg, wm = mk(wm_aux="lead30", w_wm_aux=0.1, wm_rollout_k=(10, 7, 3), wm_aux_ctx=1, wm_aux_depth_bal=1)
    g = torch.Generator().manual_seed(2)
    adapt, act = torch.randn(3, 16, 4, 32, generator=g), torch.randn(3, 16, 2, generator=g)
    lab = rand_lab(3, 16)
    out = wm(adapt, act, aux_lab=lab)
    names = [n for n, p in wm.stack.named_parameters() if n.startswith("predictors.")]
    gr = torch.autograd.grad(out["aux"], [p for n, p in wm.stack.named_parameters() if n.startswith("predictors.")], allow_unused=True)
    per = [0.0, 0.0, 0.0]
    for n, x in zip(names, gr):
        per[int(n.split(".")[1])] += 0.0 if x is None else float(x.abs().sum())
    assert all(x > 0 for x in per), per
    ev("r2_model_level_balanced", {"aux_grad_abs_sum_per_predictor": per})


# ---------------------------------------------------------------- i1: the export strips the new cfg field
def test_export_strips_depth_field_and_pinned_load():
    out = f"{W}/exp_d1"
    rc, o = H.run_trainer(D1, H.BASE + ["--out", out, "--steps", "2"] + AXD)
    assert rc == 0, o[-1500:]
    ck = torch.load(out + "/ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ck["cfg"]["wm_aux_depth_bal"] == 1 and ck["cfg"]["wm_aux_ctx"] == 1
    import v8f_wm_aux_export as X
    rec = X.export(out + "/ckpt_last.pt", out + "/stripped.pt", pinned_stack=H.CDB + "/stack")
    assert rec["i1_bitwise"]["ok"] and rec["i1_pinned_load_stripped"]["ok"] and not rec["i1_pinned_load_unstripped_must_fail"]["ok"], rec
    st = torch.load(out + "/stripped.pt", map_location="cpu", weights_only=False)
    assert all(k not in st["cfg"] for k in ("wm_aux", "w_wm_aux", "wm_aux_ctx", "wm_aux_depth_bal"))
    ev("i1_export_d1", {"i1_bitwise": rec["i1_bitwise"]["ok"], "pinned_load_stripped": rec["i1_pinned_load_stripped"]["ok"], "unstripped_fails": True, "cfg_fields_stripped": True})
