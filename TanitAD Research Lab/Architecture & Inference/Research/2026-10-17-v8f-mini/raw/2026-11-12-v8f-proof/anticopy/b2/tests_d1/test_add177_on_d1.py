"""ADD177 section 4 re-run ON tree_d1 (ADD178 section 3: everything ADD177 section 4 requires still holds on this tree). Copy of tests_c1/test_axc1.py with the tree switched; original ADD177 (AXC1) tests on tree_c1: synthetic world only, CPU, one thread. Run the WHOLE file: PY -m pytest -q test_axc1.py
Card section 4: R2 gradient on the new path, R3 controls c1 to c4, R4 mutations m1 to m4, p1' identity at --wm-aux-ctx 0. Evidence: work_c1/EVIDENCE_*.json"""
import copy, importlib.util, json, os, sys, types
from pathlib import Path
import pytest, torch
import torch.nn.functional as F
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/anticopy/b2/tests")
import helpers as H
C1 = "F:/TanitAD-scratch/v8proof/anticopy/b2/tree_d1"
B2 = H.B2
MUT = "F:/TanitAD-scratch/v8proof/anticopy/b2/tests_c1/mut_run_c1.py"
for p in (C1 + "/stack", C1 + "/stack/scripts"):
    sys.path.insert(0, p)
from tanitad.models import v8f_mini as M  # noqa: E402
import v8f_mini_train as TRN  # noqa: E402
torch.set_num_threads(1)
W = "F:/TanitAD-scratch/v8proof/anticopy/b2/work_d1/adstac"
os.makedirs(W, exist_ok=True)
LEAD = H.write_lead_npz(W + "/lead.npz")
AX = ["--lead-train", LEAD, "--wm-aux", "lead30", "--w-wm-aux", "0.05", "--wm-rollout-k", "10", "7", "3"]
TINY = dict(d=32, ff=64, heads=4, n_q=2, depth_s=1, depth_t=1, depth_o=1, nb=6, wm="b", hmax=16)
EV = {}


def sc(out):
    return json.load(open(out + "/selfcheck.json"))


def ev(name, obj):
    EV[name] = obj
    json.dump(EV, open(W + "/EVIDENCE_ADD177_SEC4_ON_D1.json", "w"), indent=1, default=str)


def run_c1(out, extra, mutate=None, tree=C1):
    if mutate:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env["PYTHONPATH"] = ";".join([tree + "/stack", tree + "/stack/scripts", tree])
        import subprocess
        r = subprocess.run([H.PY, "-P", MUT, tree, mutate] + H.BASE + ["--out", out] + extra, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=tree + "/stack/scripts", timeout=900)
        return r.returncode, r.stdout + r.stderr
    return H.run_trainer(tree, H.BASE + ["--out", out] + extra)


# ---------------------------------------------------------------- the clean ctx-1 selfcheck: R2, R3 c1 to c4, i2/i3, weight
def test_clean_ctx1_selfcheck_passes():
    out = f"{W}/clean_ctx1"
    rc, o = run_c1(out, AX + ["--wm-aux-ctx", "1", "--selfcheck-only"])
    assert rc == 0 and "SELFCHECK PASS" in o, o[-1500:]
    s = sc(out)
    p = s["wm_aux_probe"]
    assert p["pass"] and abs(p["measured_weight_in_total"] - 0.05) < 1e-4
    assert all(x > 0 and x == x and x != float("inf") for x in p["predictor_grad_diff_per_level"]), p["predictor_grad_diff_per_level"]      # R2
    assert all(x > 0 for x in p["head_grad_diff_per_level"])
    cp = p["ctx_probe"]
    assert cp["c1_reach111_term_diff"] == 0.0 and cp["c2_h0_diff_per_level"] == [0.0, 0.0, 0.0] and all(x > 0 for x in cp["c2_later_diff_per_level"])      # R3 c1, c2
    for k in ("head_grad_at_w0", "predictor_grad_diff_w0_repeat", "control_repeat_total_diff", "control_repeat_grad_diff", "control_allmasked_term",
              "control_allmasked_total_diff", "control_allmasked_head_grad_diff", "control_allmasked_predictor_grad_diff"):
        assert p[k] == 0.0, (k, p[k])                                                                                                          # R3 c3
    assert p["i2_forward_infer_bit_identical_without_heads"] is True and p["i3_head_calls_in_forward_infer"] == 0 and p["i3_head_calls_in_loss"] == 6
    rb = s["levers"]["wm_aux_ctx_readback"]
    assert rb["aux_ctx"] == [[1], [1], [1]] and rb["loss_ctx"] == [[3], [3], [3]] and s["levers"]["wm_aux_ctx"] == 1                           # R3 c4
    ev("clean_ctx1", {"predictor_grad_diff_per_level": p["predictor_grad_diff_per_level"], "ctx_probe": cp, "readback": rb, "measured_weight": p["measured_weight_in_total"], "controls_exact_zero": True})


# ---------------------------------------------------------------- R4: each mutation makes the selfcheck RED
@pytest.mark.parametrize("mut,needle", [
    ("m1", "lever wm_aux_ctx: 1 declared but the auxiliary's free run at level 1 received context [3]"),
    ("m2", "lever wm_aux_ctx: declared 1 but built 0"),
    ("m3", "EXACTLY 0.0 = the imagined state is detached"),
    ("m4", "lever wm_aux_ctx: 1 declared but the auxiliary's free run at level 1 received context []"),
])
def test_r4_mutation_is_red(mut, needle):
    rc, o = run_c1(f"{W}/{mut}", AX + ["--wm-aux-ctx", "1", "--selfcheck-only"], mutate=mut)
    assert rc != 0 and "ZZDVB-REFUSEDZZ" in o and needle in o, (rc, o[-1800:])
    ev(f"R4_{mut}_trainer_selfcheck", {"rc": rc, "needle": needle, "refused": True, "tail": o[-600:]})


# ---------------------------------------------------------------- refusals
def test_refusals():
    rc, o = run_c1(f"{W}/r_off", ["--wm-aux", "off", "--w-wm-aux", "0.0", "--wm-aux-ctx", "1", "--selfcheck-only"])
    assert rc != 0 and "wm_aux_ctx" in o, o[-600:]
    rc, o = run_c1(f"{W}/r_k1", ["--lead-train", LEAD, "--wm-aux", "lead30", "--w-wm-aux", "0.05", "--wm-aux-ctx", "1", "--selfcheck-only"])
    assert rc != 0 and "ZZDVB-REFUSEDZZ" in o and "every rollout_k 1" in o, o[-900:]
    rc, o = run_c1(f"{W}/r_2", AX + ["--wm-aux-ctx", "2", "--selfcheck-only"])
    assert rc != 0 and "invalid choice" in o
    assert M.V8FMiniConfig(**TINY).wm_aux_ctx == 0 and "wm_aux_ctx" in M.WM_AUX_CFG_FIELDS
    with pytest.raises(ValueError, match="wm_aux_ctx"):
        M.V8FMiniConfig(**TINY, wm_aux_ctx=1)
    with pytest.raises(ValueError, match="wm_aux_ctx"):
        M.V8FMiniConfig(**TINY, wm_aux="lead30", w_wm_aux=0.1, wm_aux_ctx=2)


# ---------------------------------------------------------------- p1' (synthetic form): ctx 0 = tree_b2, selfcheck record and 20 CPU steps bit for bit
def test_p1prime_ctx0_identity():
    outs = {}
    for tag, tree, extra in (("b2", B2, []), ("c1", C1, []), ("c1x", C1, ["--wm-aux-ctx", "0"])):
        out = f"{W}/p1_{tag}"
        rc, o = H.run_trainer(tree, H.BASE + ["--out", out, "--steps", "20"] + AX + extra)
        assert rc == 0, o[-1500:]
        outs[tag] = (torch.load(out + "/ckpt_last.pt", map_location="cpu", weights_only=False), sc(out))
    a, b, c = outs["b2"][0]["model"], outs["c1"][0]["model"], outs["c1x"][0]["model"]
    assert list(a) == list(b) == list(c) and all(torch.equal(a[k], b[k]) and torch.equal(a[k], c[k]) for k in a)
    sa, sb, sx = outs["b2"][1], outs["c1"][1], outs["c1x"][1]
    cmp = sorted(k for k in sa if k not in ("argv_sha", "info"))                                      # every record of the selfcheck except the argv hash and the paths in info
    assert {"levers", "live", "declared_vs_built", "wm_aux_probe"} <= set(cmp)
    for k in cmp:
        assert sa[k] == sb[k] == sx[k], k
    assert sorted(sa) == sorted(sb) == sorted(sx) and "ctx_probe" not in sb["wm_aux_probe"] and "wm_aux_ctx" not in sb["levers"] and "wm_aux_ctx_readback" not in sb["levers"]
    ev("p1prime_synthetic", {"n_tensors": len(a), "all_bit_identical": True, "keys_equal": True, "levers_live_dvb_probe_equal": True, "steps": 20, "arms": ["b2 (flag absent)", "c1 (flag absent)", "c1 (--wm-aux-ctx 0)"]})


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


def manual_aux(wm, adapt, act, lab, ks, ctx):
    st = wm.stack
    z1 = wm.z1(adapt)
    a = wm.scale_actions(act)[:, :-1]
    enc = st.encode(z1, a)
    fm = wm.frame_map(z1.shape[1])
    hub = lambda x, y: F.huber_loss(x, y, delta=M.WM_AUX_HUBER_DELTA)  # noqa: E731

    def comps(lv, items):
        sb, sg, sr = [], [], []
        for b, s, f in items:
            if not lab["frame_ok"][b, f]:
                continue
            o = wm.aux_heads[lv - 1](s)
            if lab["wmaux_bce_m"][b, f]:
                sb.append(F.binary_cross_entropy_with_logits(o[0], lab["wmaux_pres"][b, f]))
            if lab["wmaux_near"][b, f]:
                sg.append(hub(o[1], lab["wmaux_gap"][b, f]))
                if lab["wmaux_rate_ok"][b, f]:
                    sr.append(hub(o[2], lab["wmaux_rate"][b, f]))
        m = lambda v: torch.stack(v).mean() if v else torch.zeros(())  # noqa: E731
        return torch.stack([m(sb), m(sg), m(sr)])
    E, I = [], []
    for lv in (1, 2, 3):
        z = enc.z[lv - 1]
        T_ = z.shape[1]
        E.append(comps(lv, [(b, z[b, m], int(fm[lv - 1][m])) for b in range(z.shape[0]) for m in range(T_)]))
        k = ks[lv - 1]
        plan = enc.idm_target[0] if lv == 1 else enc.act[lv - 1]
        items = []
        for i in range(T_ - 1):
            nv = min(k, T_ - 1 - i)
            r = st.rollout(lv, z[:, i], plan[:, i:i + nv], context=ctx)                # the hand computation: ONE step at a time, the history `ctx` states long
            items += [(b, r[b, h], int(fm[lv - 1][i + h + 1])) for b in range(z.shape[0]) for h in range(nv)]
        I.append(comps(lv, items))
    return 0.5 * torch.stack(E).mean(0) + 0.5 * torch.stack(I).mean(0)


@pytest.mark.parametrize("ks", [(1, 1, 1), (3, 2, 1), (10, 7, 3)])
def test_ctx1_term_equals_hand_computation(ks):
    cfg, wm = mk(wm_aux="lead30", w_wm_aux=0.1, wm_rollout_k=ks, wm_aux_ctx=1)
    g = torch.Generator().manual_seed(4)
    adapt, act = torch.randn(3, 16, 4, 32, generator=g), torch.randn(3, 16, 2, generator=g)
    lab = rand_lab(3, 16)
    out = wm(adapt, act, aux_lab=lab)
    c = manual_aux(wm, adapt, act, lab, ks, 1)
    got = torch.stack([out["aux_bce"], out["aux_gap"], out["aux_rate"]])
    assert torch.allclose(got, c, rtol=1e-4, atol=1e-6), (got, c)
    if ks != (1, 1, 1):                                                                    # and it is NOT the context-3 value where the history is longer than one
        wm.aux_ctx = 0
        c3 = manual_aux(wm, adapt, act, lab, ks, 3)
        got0 = wm(adapt, act, aux_lab=lab)
        assert torch.allclose(torch.stack([got0["aux_bce"], got0["aux_gap"], got0["aux_rate"]]), c3, rtol=1e-4, atol=1e-6)
        assert not torch.allclose(got, c3, rtol=1e-6, atol=1e-8)
    else:
        wm.aux_ctx = 0
        o0 = wm(adapt, act, aux_lab=lab)
        assert float(o0["aux"].detach()) == float(out["aux"].detach())                                       # c1 at model level: exactly equal at reach (1, 1, 1)


def test_r2_gradient_reaches_predictors_only_through_the_reroll():
    cfg, wm = mk(wm_aux="lead30", w_wm_aux=0.1, wm_rollout_k=(10, 7, 3), wm_aux_ctx=1)
    g = torch.Generator().manual_seed(2)
    adapt, act = torch.randn(3, 16, 4, 32, generator=g), torch.randn(3, 16, 2, generator=g)
    lab = rand_lab(3, 16)
    z1 = wm.z1(adapt)
    a = wm.scale_actions(act)[:, :-1]
    cap = {}
    wm.stack.loss(z1, a, capture=cap)
    garbage = {lv: torch.full_like(v.detach(), 7.0) for lv, v in cap["pred"].items()}            # the level loss's own run, replaced by constants: ctx 1 must not read it
    t_real = wm.aux_terms(cap["enc"], cap["pred"], lab, 16)["aux"]
    t_garb = wm.aux_terms(cap["enc"], garbage, lab, 16)["aux"]
    assert float(t_real) == float(t_garb)
    gr = torch.autograd.grad(t_garb, [p for n, p in wm.stack.named_parameters() if n.startswith("predictors.")], allow_unused=True)
    per = [0.0, 0.0, 0.0]
    names = [n for n, p in wm.stack.named_parameters() if n.startswith("predictors.")]
    for n, x in zip(names, gr):
        per[int(n.split(".")[1])] += 0.0 if x is None else float(x.abs().sum())
    assert all(x > 0 for x in per), per
    ev("r2_model_level", {"aux_grad_abs_sum_per_predictor_with_level_loss_run_replaced_by_constants": per})
    wm.aux_ctx = 0
    t0 = wm.aux_terms(cap["enc"], garbage, lab, 16)["aux"]
    assert float(t0) != float(t_garb)                                                           # at ctx 0 the same replacement DOES change the term: the two forms read different runs


# ---------------------------------------------------------------- R4 readings at model level (the numbers the trainer's G-DVB reaches before the probe does)
def load_mut(mut):
    src = open(C1 + "/stack/tanitad/models/v8f_mini.py", encoding="utf-8", newline="").read()
    pat = {"m1": ('False, context=1)["pred"]', 'False, context=None)["pred"]'), "m3": ('False, context=1)["pred"]\n', 'False, context=1)["pred"].detach()\n'),
           "m4": ('if self.aux_ctx == 1:', 'if False:')}[mut]
    assert src.count(pat[0]) == 1
    name = f"mut_v8f_mini_{mut}"
    mod = types.ModuleType(name); mod.__file__ = C1 + "/stack/tanitad/models/v8f_mini.py"
    sys.modules[name] = mod
    exec(compile(src.replace(*pat), mod.__file__, "exec"), mod.__dict__)
    return mod


def heads_input(wm, adapt, act, lab):
    got = {}
    hooks = [h.register_forward_hook(lambda _m, i, _o, _l=l: got.__setitem__(_l, i[0].detach().clone()) if i[0].dim() == 4 else None) for l, h in enumerate(wm.aux_heads)]
    wm(adapt, act, aux_lab=lab)
    for h in hooks:
        h.remove()
    return got


@pytest.mark.parametrize("mut", ["m1", "m3", "m4"])
def test_r4_readings_model_level(mut):
    MM = load_mut(mut)
    cfg = MM.V8FMiniConfig(**{**TINY, "wm_aux": "lead30", "w_wm_aux": 0.1, "wm_rollout_k": (10, 7, 3), "wm_aux_ctx": 1})
    torch.manual_seed(0)
    wm = MM.WMAux(cfg)
    g = torch.Generator().manual_seed(4)
    adapt, act = torch.randn(3, 16, 4, 32, generator=g), torch.randn(3, 16, 2, generator=g)
    lab = rand_lab(3, 16)
    ba = wm.built_aux(16)
    wm.aux_ctx = 1
    g1 = heads_input(wm, adapt, act, lab)
    wm.aux_ctx = 0
    g0 = heads_input(wm, adapt, act, lab)
    wm.aux_ctx = 1
    h0 = [float((g0[l][:, :, 0] - g1[l][:, :, 0]).abs().max()) for l in range(3)]
    later = [float((g0[l][:, :, 1:] - g1[l][:, :, 1:]).abs().max()) for l in range(3)]
    out = wm(adapt, act, aux_lab=lab)
    gr = torch.autograd.grad(out["aux"], [p for n, p in wm.stack.named_parameters() if n.startswith("predictors.")], allow_unused=True)
    names = [n for n, p in wm.stack.named_parameters() if n.startswith("predictors.")]
    per = [0.0, 0.0, 0.0]
    for n, x in zip(names, gr):
        per[int(n.split(".")[1])] += 0.0 if x is None else float(x.abs().sum())
    rec = {"c4_aux_ctx": ba["aux_ctx"], "c4_loss_ctx": ba["loss_ctx"], "c2_h0_diff": h0, "c2_later_diff": later, "aux_grad_per_predictor": per}
    ev(f"R4_{mut}_model_level_readings", rec)
    if mut == "m1":
        assert ba["aux_ctx"] == [[3], [3], [3]] and later == [0.0, 0.0, 0.0]       # c4 reads 3, the two forms are the same run: c2 later steps 0.0
    if mut == "m4":
        assert ba["aux_ctx"] == [[], [], []] and later == [0.0, 0.0, 0.0]           # c4 reads no aux run, c2 reads as ctx 0
    if mut == "m3":
        assert per == [0.0, 0.0, 0.0] and ba["aux_ctx"] == [[1], [1], [1]]          # the predictor gradient of the term is exactly 0.0 at every level


# ---------------------------------------------------------------- i1: the export strips the new cfg field; the pinned class loads the stripped checkpoint
def test_export_strips_ctx_field_and_pinned_load():
    out = f"{W}/exp_ctx1"
    rc, o = H.run_trainer(C1, H.BASE + ["--out", out, "--steps", "2"] + AX + ["--wm-aux-ctx", "1"])
    assert rc == 0, o[-1500:]
    ck = torch.load(out + "/ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ck["cfg"]["wm_aux_ctx"] == 1
    import v8f_wm_aux_export as X
    rec = X.export(out + "/ckpt_last.pt", out + "/stripped.pt", pinned_stack=H.CDB + "/stack")
    assert rec["i1_bitwise"]["ok"] and rec["i1_pinned_load_stripped"]["ok"] and not rec["i1_pinned_load_unstripped_must_fail"]["ok"], rec
    st = torch.load(out + "/stripped.pt", map_location="cpu", weights_only=False)
    assert "wm_aux_ctx" not in st["cfg"] and "wm_aux" not in st["cfg"] and "w_wm_aux" not in st["cfg"]
    ev("i1_export_ctx1", {"i1_bitwise": rec["i1_bitwise"]["ok"], "pinned_load_stripped": rec["i1_pinned_load_stripped"]["ok"], "unstripped_fails": True, "cfg_field_stripped": True})
