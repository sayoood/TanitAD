"""E-GATE-K gate_scale: tiny CPU-built refc decoder (2 layers, d=16), no checkpoint.  Run the WHOLE file.

(a) k scales every bev_wp.gate EXACTLY (float32): after = k x before, for k in {0.5, 1, 2, 4} and an inexact k; k = 1 is a bit-identical no-op and
    the decoder pass equals the unscaled decoder bit-for-bit; k = 2 MOVES the decoder pass (the probe can see the branch);
(b) G1 record check (verify_record) passes a real record and goes RED on: a gate edited after the load, a wrong k, rc != 0, all-zero gates;
(c) G1-MUT: scaling only 3 of 4 gates (model-level skip_last AND the record-level mutation) fails G1;
(d) mutation: the multiply line is neutralised in the SOURCE -> the exactness check goes RED;
(e) a model without bev_wp / wrong layer count / non-float32 / k <= 0 or NaN is REFUSED;
(f) the loader wrapper is a drop-in, records EVERY load, and verify_at_end catches a reload that undoes the scaling;
(g) CLI refuses a missing / invalid --gate-scale, and --check-record --mutate exits 3 on a real record.
"""
import copy
import json
import os
import sys
import types

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
import gate_scale as GS  # noqa: E402
from tanitad.models import refc_bev_coupling as bevc  # noqa: E402
from tanitad.refs import refc  # noqa: E402

S, N, B, D, DBEV = 8, 5, 2, 16, 6
GATES4 = [0.0742, -0.0507, -0.0238, 0.0561]        # A1's four trained gates (X3 record)


def make_decoder(layers=2, gates=None, seed=0):
    torch.manual_seed(seed)
    cfg = refc.DecoderConfig(d=D, n_heads=2, layers=layers, ff_mult=2, aux_hidden=16, diffusion_steps=2)
    dec = refc.AnchoredDiffusionDecoder(feat_dim=12, n_steps=S, d_meas=4, d_ctx=4, tac_latent_dim=4, anchors=torch.randn(N, S, 2),
                                        cfg=cfg, hierarchy=False, graft_maneuver=False, graft_target_latent=False, grounded_selector=False)
    assert dec.attach_bev_coupling(bevc.BEVCouplingConfig(enable=True), d_bev=DBEV) > 0
    gates = gates or GATES4[:layers]
    with torch.no_grad():
        for ly, g in zip(dec.layers, gates):
            ly.bev_wp.gate.fill_(g)
    return dec.eval()


def inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    gh, gw = bevc.BEVCouplingConfig().grid.shape
    return dict(kv=torch.randn(B, 7, D, generator=g), cond=torch.randn(B, D, generator=g),
                x_est=torch.randn(B, N, S, 2, generator=g) * 5 + torch.tensor([10.0, 0.0]), bev=torch.randn(B, DBEV, gh, gw, generator=g))


def run(dec, inp):
    with torch.no_grad():
        return dec._decode(inp["kv"], inp["cond"], inp["x_est"], 0, bev=inp["bev"])


def finish(rec, k, *, rc=0, model=None):
    """Complete a scale record the way main() does (at_end = a fresh read of the model)."""
    r = dict(rec)
    r["gates_at_end"] = GS._gate_values(GS.find_bev_gates(model)) if model is not None else rec["gates_after"]
    r["rc"] = rc
    return r


@pytest.mark.parametrize("k", [0.5, 1.0, 2.0, 4.0, 0.3])
def test_a_scale_is_exact_float32(k):
    dec = make_decoder()
    rec = GS.scale_gates(dec, k, expect_layers=2)
    assert rec["n_gates"] == 2 and rec["k"] == k
    for (n, p), (n2, b) in zip(GS.find_bev_gates(dec), rec["gates_before"].items()):
        want = float(torch.tensor(b[0], dtype=torch.float32) * torch.tensor(k, dtype=torch.float32))
        assert float(p.detach()) == want, (n, float(p.detach()), want)
    assert GS.verify_record(finish(rec, k, model=dec), k, expect_layers=2) == []


def test_a_k1_is_bit_identical_and_k2_moves_the_output():
    inp = inputs()
    ref = make_decoder()
    c_ref, o_ref = run(ref, inp)
    d1 = make_decoder()
    GS.scale_gates(d1, 1.0, expect_layers=2)
    c1, o1 = run(d1, inp)
    assert torch.equal(c1, c_ref) and torch.equal(o1, o_ref), "k = 1 is not a bit-identical no-op"
    d2 = make_decoder()
    GS.scale_gates(d2, 2.0, expect_layers=2)
    c2, o2 = run(d2, inp)
    assert not torch.equal(o2, o_ref) and float((o2 - o_ref).abs().max()) > 1e-4, "k = 2 must move the output: otherwise the probe is blind"


def test_b_g1_record_goes_red_on_each_defect():
    dec = make_decoder()
    rec = finish(GS.scale_gates(dec, 2.0, expect_layers=2), 2.0, model=dec)
    assert GS.verify_record(rec, 2.0, expect_layers=2) == []
    bad = copy.deepcopy(rec)
    bad["gates_at_end"][next(iter(bad["gates_at_end"]))][0] += 1e-6          # a gate edited after the load
    assert GS.verify_record(bad, 2.0, expect_layers=2)
    assert GS.verify_record(rec, 4.0, expect_layers=2)                       # declared k != recorded k
    assert GS.verify_record(dict(rec, rc=1), 2.0, expect_layers=2)
    assert GS.verify_record(rec, 2.0, expect_layers=4)                       # wrong layer count
    zero = copy.deepcopy(rec)
    for key in ("gates_before", "gates_after", "gates_at_end"):
        zero[key] = {n: [0.0] for n in zero[key]}
    assert any("all-zero" in m for m in GS.verify_record(zero, 2.0, expect_layers=2))
    assert GS.verify_record(dict(rec, mode="knockout"), 2.0, expect_layers=2)
    assert GS.verify_record(rec, float("nan"), expect_layers=2)


def test_c_g1_mut_three_of_four_gates_fails_g1():
    dec = make_decoder(layers=4)
    rec = GS.scale_gates(dec, 2.0, expect_layers=4, skip_last=1)             # model-level: the last gate stays
    assert GS.verify_record(finish(rec, 2.0, model=dec), 2.0, expect_layers=4), "G1 did not catch 3-of-4 scaling"
    good = finish(GS.scale_gates(make_decoder(layers=4), 2.0, expect_layers=4), 2.0)
    assert GS.verify_record(good, 2.0, expect_layers=4) == []
    mut = GS.mutate_record_skip_last(good, 2.0)                              # record-level: the same defect over a real record
    assert GS.verify_record(mut, 2.0, expect_layers=4)
    assert mut["gates_after"] != good["gates_after"]


def test_d_mutation_neutralised_multiply_line_turns_exactness_red():
    src = open(os.path.join(os.path.dirname(HERE), "code", "gate_scale.py"), encoding="utf-8").read()
    marker = "param.mul_(k)  # GK-SCALE-LINE"
    assert src.count(marker) == 1
    mut = types.ModuleType("gate_scale_mut")
    sys.modules["gate_scale_mut"] = mut
    exec(compile(src.replace(marker, "pass  # MUTATED"), "gate_scale_mut", "exec"), mut.__dict__)
    dec = make_decoder()
    rec = finish(mut.scale_gates(dec, 2.0, expect_layers=2), 2.0, model=dec)
    assert mut.verify_record(rec, 2.0, expect_layers=2), "with the multiply neutralised the record check must be RED"
    assert GS.verify_record(rec, 2.0, expect_layers=2), "... and the real checker agrees"


def test_e_refusals():
    with pytest.raises(GS.GateScaleRefused):
        GS.scale_gates(torch.nn.Linear(2, 2), 2.0)                           # no bev_wp at all
    with pytest.raises(GS.GateScaleRefused):
        GS.scale_gates(make_decoder(), 2.0, expect_layers=4)                 # wrong count
    for bad_k in (0.0, -1.0, float("nan"), float("inf"), "x", None):
        with pytest.raises(GS.GateScaleRefused):
            GS.scale_gates(make_decoder(), bad_k, expect_layers=2)
    dec = make_decoder().double()
    with pytest.raises(GS.GateScaleRefused):
        GS.scale_gates(dec, 2.0, expect_layers=2)                            # float64 gates: the exactness claim is float32
    assert GS.ckpt_has_bev_wp(["core.decoder.layers.0.bev_wp.gate"]) and not GS.ckpt_has_bev_wp(["bev_wp_other", "agent_gate"])


def test_f_loader_wrapper_dropin_records_every_load_and_catches_a_reload():
    model1, model2 = make_decoder(), make_decoder()
    models = iter([model1, model2])
    orig = lambda ckpt, config, device="cpu", precision="auto": (next(models), "cfg", "args", "rec", "meta")  # noqa: E731
    holder = {}
    fn = GS.wrap_loader(orig, k=2.0, expect_layers=2, holder=holder)
    out1 = fn("c.pt", "cfg.json", "cpu", "auto")
    out2 = fn("c.pt", "cfg.json", "cpu", "auto")
    assert out1[1:] == ("cfg", "args", "rec", "meta") and out1[0] is model1 and out2[0] is model2
    assert len(holder["loads"]) == 2
    ends = GS.verify_at_end(holder)
    assert len(ends) == 2
    rec = GS.build_record(holder, k=2.0, expect=2, rc=0, ends=ends, bargv=["--out", "x"], wall_s=1.0)
    assert rec["g1_pass"] and rec["n_loads"] == 2 and rec["all_loads_identical"]
    with torch.no_grad():
        GS.find_bev_gates(model1)[0][1].fill_(0.1)                           # a reload that undoes the scaling is caught
    with pytest.raises(GS.GateScaleRefused):
        GS.verify_at_end(holder)
    with pytest.raises(GS.GateScaleRefused):
        GS.verify_at_end({})
    # the harness loading two DIFFERENT checkpoints must not pass as one arm
    h2 = {}
    ms = iter([make_decoder(), make_decoder(gates=[0.3, 0.2])])
    fn2 = GS.wrap_loader(lambda c, cf, d="cpu", p="auto": (next(ms),), k=2.0, expect_layers=2, holder=h2)
    fn2("a", "b"); fn2("a", "b")
    r2 = GS.build_record(h2, k=2.0, expect=2, rc=0, ends=GS.verify_at_end(h2), bargv=[], wall_s=0.0)
    assert not r2["g1_pass"] and not r2["all_loads_identical"]


def test_g_cli(tmp_path):
    assert GS.main(["pkg", "--", "--out", "x"]) == 2
    assert GS.main(["pkg", "--gate-scale", "0", "--", "--out", "x"]) == 2
    assert GS.main(["pkg", "--gate-scale", "abc", "--", "--out", "x"]) == 2
    assert GS.main(["pkg"]) == 2
    assert GS.main(["--check-record", "r.json"]) == 2
    dec = make_decoder(layers=4)
    rec = finish(GS.scale_gates(dec, 2.0, expect_layers=4), 2.0, model=dec)
    rec["all_loads_identical"] = True
    p = tmp_path / "gatek_record.json"
    p.write_text(json.dumps(rec))
    assert GS.main(["--check-record", str(p), "--gate-scale", "2", "--expect-layers", "4"]) == 0
    assert GS.main(["--check-record", str(p), "--gate-scale", "4", "--expect-layers", "4"]) == 3      # wrong k
    assert GS.main(["--check-record", str(p), "--gate-scale", "2", "--expect-layers", "4", "--mutate"]) == 3   # G1-MUT is RED
