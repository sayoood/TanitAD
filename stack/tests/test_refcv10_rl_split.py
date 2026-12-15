"""R10-RL WP-A1: the gen / rank split of the decoder's last layer (`--r10-rl-split`, `DecoderConfig.r10_rl_split`, default OFF), its warm start
(`refcv10_rl_resume`), its trainable list (`refcv10_rl`) and its replay by the eval loader.  CPU only, on a REAL `RefCV3Model` (the tiny refcv8 rig of
`test_ddv2_refcv10.py`; its decoder has 2 layers, so L = 1 here and 3 on A1X-C).  RUN AS A WHOLE FILE (module fixtures).

* default OFF is a no-op: the forward's output digest equals a LITERAL taken from the unmodified tree at 9887c2a1, and the state_dict is the old one;
* parity: split ON + warm start from the unsplit weights reproduces every output tensor (plans AND confidences) bit for bit, and a control
  (the split model BEFORE the warm start) does not;
* reachability / isolation: one backward of a loss on the emitted plan reaches every gen tensor; three named frozen tensors read exactly 0.0; with ONE sampler
  pass fixed, perturbing only gen moves the plan and not the confidence / ranking query, perturbing only rank moves the confidence and not the plan;
* the trainable list: the optimiser's names equal the literal list; a list missing one gen tensor fails the check;
* loader: a split checkpoint + its config is rebuilt and strict-loaded by `refcv7_loader.build_model`;
* MUTATIONS (a COPY of the source is exec'd in a subprocess; the same checks must go RED, and the unmutated control must be GREEN).
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

STACK = Path(__file__).resolve().parents[1]
REPO = STACK.parent
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

#: sha256 of every output tensor of the rig's opened forward on the UNMODIFIED tree, per (machine, torch version): floating point is bit-identical on one
#: machine and torch build but NOT across them (MM 2026-12-15: Thor's aarch64 / torch 2.13 differs from the dev box's x86 / torch 2.11). Each entry was
#: measured twice on the unmodified tree (dev box: git 9887c2a1; Thor: git 4cb9ee52, same refc build); 408 state keys, 14,767,695 params on both.
GOLDEN_DIGESTS = {
    ("AMD64", "2.11.0+cu128"): "e18d0a67b8518cfcb1159c16b8670b4e7d3bd79c77a11bdab52ecda552739c60",
    ("aarch64", "2.13.0+cu130"): "702915b0e9ff02d68579a59c85370b01fc1eef8f8a5c4bfda568a36a19a958d0",
}
GOLDEN_NSTATE, GOLDEN_NPARAM = 408, 14767695
#: the gen list of the tiny rig (L = 1): 27 tensors -- layers.1 (21), adaln.1 (2), r8_mod.proj.1 (2), cascade.control_heads.1 (2)
LITERAL_GEN = (
    "core.decoder.adaln.1.scale_shift_mlp.1.bias", "core.decoder.adaln.1.scale_shift_mlp.1.weight",
    "core.decoder.cascade.control_heads.1.bias", "core.decoder.cascade.control_heads.1.weight",
    "core.decoder.layers.1.agent_gate",
    "core.decoder.layers.1.cross.in_proj_bias", "core.decoder.layers.1.cross.in_proj_weight",
    "core.decoder.layers.1.cross.out_proj.bias", "core.decoder.layers.1.cross.out_proj.weight",
    "core.decoder.layers.1.cross_agent.in_proj_bias", "core.decoder.layers.1.cross_agent.in_proj_weight",
    "core.decoder.layers.1.cross_agent.out_proj.bias", "core.decoder.layers.1.cross_agent.out_proj.weight",
    "core.decoder.layers.1.film.to_scale_shift.bias", "core.decoder.layers.1.film.to_scale_shift.weight",
    "core.decoder.layers.1.mlp.0.bias", "core.decoder.layers.1.mlp.0.weight",
    "core.decoder.layers.1.mlp.2.bias", "core.decoder.layers.1.mlp.2.weight",
    "core.decoder.layers.1.norm_a.bias", "core.decoder.layers.1.norm_a.weight",
    "core.decoder.layers.1.norm_f.bias", "core.decoder.layers.1.norm_f.weight",
    "core.decoder.layers.1.norm_q.bias", "core.decoder.layers.1.norm_q.weight",
    "core.decoder.r8_mod.proj.1.bias", "core.decoder.r8_mod.proj.1.weight",
)
RANK_EXTRA_PARAMS = 18209          # MEASURED: sum(split) - sum(unsplit) on the tiny rig (25 rank tensors)
SPLIT = ["--r10-rl-split"]
NAMED_FROZEN = ("core.decoder.layers.0.mlp.2.weight", "core.decoder.rl_rank.layer.mlp.2.weight")      # a layer-(L-1) tensor, a rank tensor


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the checks (shared by the pytest tests and the mutation subprocess): each returns the list of FAILURE lines, [] = green                      #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def _mods():
    import _refcv8_rig as R
    import _r10rl_digest as D
    return R, D, R.trainer()


def _perturb(m, seed=5, scale=0.02, names=None):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            d = scale * torch.randn(p.shape, generator=g)         # drawn for EVERY parameter, so the stream does not depend on `names`
            if names is None or n in names:
                p.add_(d)


def check_noop() -> list:
    R, D, T = _mods()
    from tanitad.refs import refc, refc_v3 as v3
    cfg, m, bt, out = D.rig_forward(R, T)
    f = []
    import platform
    key = (platform.machine(), torch.__version__)
    golden = GOLDEN_DIGESTS.get(key)
    if golden is None:
        f.append(f"no golden digest for {key}: measure one on the UNMODIFIED tree on this machine and add it to GOLDEN_DIGESTS (never from a split tree)")
    elif D.digest(out) != golden:
        f.append(f"the OFF forward digest differs from the unmodified tree's on {key}")
    if len(m.state_dict()) != GOLDEN_NSTATE or sum(p.numel() for p in m.parameters()) != GOLDEN_NPARAM:
        f.append("the OFF state_dict / parameter count differs from the unmodified tree's")
    if any("rl_rank" in k for k in m.state_dict()) or m.core.decoder.rl_rank is not None or m.core.decoder.rl_split_stamp() is not None:
        f.append("the OFF model carries a rank copy")
    if refc.DecoderConfig().r10_rl_split is not False or v3.refc_v3_smoke_config(True).core.decoder.r10_rl_split is not False:
        f.append("DecoderConfig.r10_rl_split defaults to ON")
    if T.build_parser().parse_args(["--arm", "hier", "--out", "_x"]).r10_rl_split is not False:
        f.append("--r10-rl-split defaults to ON")
    return f


def _warm_models(R, D, T):
    from tanitad.refs import refcv10_rl_resume as RR
    cfg, U = R.build(T, True, n_alloc=8)
    D.open_model(U)
    _perturb(U, seed=5)                                       # the unsplit "A1X-C": weights unlike the fresh init, so a skipped copy cannot hide
    usd = {k: v.clone() for k, v in U.state_dict().items()}
    cfg, S = R.build(T, True, n_alloc=8, extra_argv=SPLIT)
    D.open_model(S)
    bt = R.batch(cfg)
    fresh = R.forward(cfg, S, bt)                             # the control: split, NOT warm-started
    rep = RR.warm_start(S, usd)
    return cfg, U, S, usd, bt, fresh, rep


def check_parity() -> list:
    R, D, T = _mods()
    cfg, U, S, usd, bt, fresh, rep = _warm_models(R, D, T)
    oU, oS = R.forward(cfg, U, bt), R.forward(cfg, S, bt)
    bad = [k for k, v in D.tensors_of(oU).items() if k not in oS or not torch.equal(v, oS[k])]
    f = [f"output {k} differs between the unsplit model and the warm-started split model" for k in bad]
    if D.digest(oU) != D.digest(oS):
        f.append("digest differs")
    return f


def _pass_state(R, D, S, cfg, bt):
    from tanitad.rl import ddv2_refcv10 as V
    dec = S.core.decoder
    with V.capture_sampler_inputs(dec) as recs:
        R.forward(cfg, S, bt)
    return V, dec, recs[0]


def _one_pass(V, dec, r, x_n, t):
    lay = V.Layout.full_of(r)
    sink = []
    with torch.no_grad(), V.bind_state(dec, r, lay) as bound:
        x0 = V.make_x0_fn(dec, r, bound, sink=sink)(x_n, t)
    return x0, sink[0][0], sink[0][1]


def check_isolation() -> list:
    """ONE sampler pass on a FIXED input: gen-only perturbation moves the plan and NOT the confidence / ranking query; rank-only the reverse."""
    R, D, T = _mods()
    from tanitad.refs import refcv10_rl as RL
    cfg, S = R.build(T, True, n_alloc=8, extra_argv=SPLIT)
    D.open_model(S)
    _perturb(S, seed=7)
    bt = R.batch(cfg)
    V, dec, r = _pass_state(R, D, S, cfg, bt)
    lay = V.Layout.full_of(r)
    x_n = V._start(dec, r, lay)
    x0, conf, lq = _one_pass(V, dec, r, x_n, 10)
    gen, rank = set(RL.gen_tensor_names(S)), set(RL.rank_tensor_names(S))
    f = []
    base = {n: p.detach().clone() for n, p in S.named_parameters()}

    def restore():
        with torch.no_grad():
            for n, p in S.named_parameters():
                p.copy_(base[n])

    _perturb(S, seed=11, scale=0.05, names=gen)
    x0g, cg, lg = _one_pass(V, dec, r, x_n, 10)
    if not torch.equal(cg, conf):
        f.append("the confidence MOVED when only gen weights were perturbed")
    if not torch.equal(lg, lq):
        f.append("the ranking query (_r8_last_q) MOVED when only gen weights were perturbed")
    if torch.equal(x0g, x0):
        f.append("CONTROL: the plan did not move when gen weights were perturbed")
    restore()
    _perturb(S, seed=13, scale=0.05, names=rank)
    x0r, cr, lr = _one_pass(V, dec, r, x_n, 10)
    if not torch.equal(x0r, x0):
        f.append("the plan MOVED when only rank weights were perturbed")
    if torch.equal(cr, conf):
        f.append("CONTROL: the confidence did not move when rank weights were perturbed")
    restore()
    x0b, cb, lb = _one_pass(V, dec, r, x_n, 10)
    if not (torch.equal(x0b, x0) and torch.equal(cb, conf) and torch.equal(lb, lq)):
        f.append("CONTROL: restoring the weights did not restore the pass")
    return f


CHECKS = {"noop": check_noop, "parity": check_parity, "isolation": check_isolation}


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the mutation subprocess                                                                                                                     #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def _install_mutant(modname: str, path: Path, old: str, new: str) -> None:
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    assert text.count(old) == 1, f"{path.name}: the mutated line moved ({text.count(old)} hits): {old!r}"
    mod = type(sys)(modname)
    mod.__file__ = str(path)
    mod.__package__ = modname.rpartition(".")[0]
    sys.modules[modname] = mod
    exec(compile(text.replace(old, new), str(path), "exec"), mod.__dict__)
    if "." in modname:
        setattr(sys.modules[modname.rpartition(".")[0]], modname.rpartition(".")[2], mod)


def _main(spec: dict) -> None:
    import tanitad.refs                                                      # noqa: F401  (the parent packages first)
    import tanitad.models                                                    # noqa: F401
    for ms in spec["mutations"]:
        _install_mutant(ms["module"], STACK / ms["path"], ms["old"], ms["new"])
    print("RESULT:" + json.dumps(CHECKS[spec["check"]]()))


MUT_CONF = {"module": "tanitad.refs.refc", "path": "tanitad/refs/refc.py",
            "old": "c_i = self.cascade.conf_heads[i](_q_rank).squeeze(-1)", "new": "c_i = self.cascade.conf_heads[i](q).squeeze(-1)"}
MUT_SKIP = {"module": "tanitad.refs.refcv10_rl_resume", "path": "tanitad/refs/refcv10_rl_resume.py",
            "old": "            dst.copy_(unsplit_sd[sk])",
            "new": "            if not rk.endswith('layer.mlp.2.bias'):\n                dst.copy_(unsplit_sd[sk])"}
MUT_DEFAULT_ARGV = {"module": "refc_v3_train", "path": "scripts/refc_v3_train.py",
                    "old": 'g8.add_argument("--r10-rl-split", action="store_true",',
                    "new": 'g8.add_argument("--r10-rl-split", action="store_true", default=True,'}
MUT_DEFAULT_CFG = {"module": "tanitad.refs.refc", "path": "tanitad/refs/refc.py",
                   "old": "    r10_rl_split: bool = False", "new": "    r10_rl_split: bool = True"}


def _run(check: str, mutations: list) -> list:
    # the inherited PYTHONPATH stays AFTER ours (MM 2026-12-15: on Thor pytest lives only in a side folder on PYTHONPATH; replacing it broke the runner)
    _pp = [str(STACK), str(STACK / "scripts"), str(STACK / "tests")] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", PYTHONPATH=os.pathsep.join(_pp))
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), json.dumps({"check": check, "mutations": mutations})],
                       capture_output=True, text=True, env=env, timeout=1500, encoding="utf-8", errors="replace")
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT:")]
    assert lines, f"the mutation runner printed no RESULT (rc {p.returncode}):\n{p.stderr[-3000:]}"
    return json.loads(lines[-1][len("RESULT:"):])


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# fixtures                                                                                                                                    #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def rig():
    R, D, T = _mods()
    cfg, U, S, usd, bt, fresh, rep = _warm_models(R, D, T)
    return dict(R=R, D=D, T=T, cfg=cfg, U=U, S=S, usd=usd, bt=bt, fresh=fresh, rep=rep)


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 1. default OFF is a no-op                                                                                                                   #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_default_off_is_a_noop_against_the_unmodified_trees_literals():
    assert check_noop() == []


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 2. the split: structure, warm start, parity                                                                                                 #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_split_adds_exactly_the_rank_keys_and_stamps_itself(rig):
    S, U = rig["S"], rig["U"]
    extra = sorted(set(S.state_dict()) - set(U.state_dict()))
    assert set(U.state_dict()) <= set(S.state_dict())                                       # every unsplit key survives under its own name
    assert len(extra) == 25 and all(k.startswith("core.decoder.rl_rank.") for k in extra)
    n = sum(p.numel() for p in S.parameters()) - sum(p.numel() for p in U.parameters())
    assert n == RANK_EXTRA_PARAMS == sum(p.numel() for k, p in S.named_parameters() if k.startswith("core.decoder.rl_rank."))
    st = S.core.decoder.rl_split_stamp()
    assert st == {"r10_rl_split": True, "last_layer": 1, "rank_modules": ["adaln", "layer", "r8_proj"], "rank_params": RANK_EXTRA_PARAMS}
    assert S.core.decoder.cfg.r10_rl_split is True and U.core.decoder.cfg.r10_rl_split is False and U.core.decoder.rl_rank is None


def test_the_split_without_the_cascade_is_refused():
    R, D, T = _mods()
    from tanitad.refs import refc
    cfg, m = R.build(T, True, n_alloc=8)
    dec = m.core.decoder
    dec.cfg.r10_rl_split = True
    dec.cascade = None
    with pytest.raises(ValueError, match="needs the F3 cascade"):
        dec.build_rl_split()


def test_warm_start_fills_both_copies_with_the_original_weights_exactly(rig):
    from tanitad.refs import refcv10_rl_resume as RR
    S, usd, rep = rig["S"], rig["usd"], rig["rep"]
    assert rep["n_rank"] == 25 and rep["n_loaded"] == len(usd) == GOLDEN_NSTATE
    assert RR.verify_warm_start(S, usd) == []
    cur = S.state_dict()
    for rk, sk in RR.rank_pairs(usd.keys()):
        assert torch.equal(cur[rk], cur[sk]) and torch.equal(cur[rk], usd[sk])              # rank == gen == the original, bit for bit


def test_rank_pairs_on_a_four_layer_key_set_follow_the_last_index_literally():
    from tanitad.refs import refcv10_rl_resume as RR
    keys = [f"core.decoder.layers.{i}.mlp.0.weight" for i in range(4)] + ["core.decoder.layers.2.mlp.0.bias", "core.decoder.adaln.3.scale_shift_mlp.1.bias",
            "core.decoder.adaln.2.scale_shift_mlp.1.bias", "core.decoder.r8_mod.proj.3.weight", "core.decoder.r8_mod.proj.0.weight",
            "core.decoder.cascade.control_heads.3.weight", "core.decoder.traj_proj.weight"]
    assert RR.last_layer_index_from_keys(keys) == 3
    assert RR.rank_pairs(keys) == [("core.decoder.rl_rank.adaln.scale_shift_mlp.1.bias", "core.decoder.adaln.3.scale_shift_mlp.1.bias"),
                                   ("core.decoder.rl_rank.layer.mlp.0.weight", "core.decoder.layers.3.mlp.0.weight"),
                                   ("core.decoder.rl_rank.r8_proj.weight", "core.decoder.r8_mod.proj.3.weight")]


def test_parity_the_warm_started_split_model_reproduces_plans_and_confidences_bit_for_bit(rig):
    R, D, cfg, U, S, bt = rig["R"], rig["D"], rig["cfg"], rig["U"], rig["S"], rig["bt"]
    oU, oS = R.forward(cfg, U, bt), R.forward(cfg, S, bt)
    names = sorted(D.tensors_of(oU))
    assert {"anchor_traj", "u0_hat", "refined_logits", "sel_score", "anchor_logits"} <= set(names)       # plans AND confidences are in the comparison
    assert [k for k in names if not torch.equal(oU[k], oS[k])] == []
    assert D.digest(oU) == D.digest(oS)
    assert torch.equal(oU["anchor_traj"], oS["anchor_traj"]) and torch.equal(oU["refined_logits"], oS["refined_logits"])
    assert S.core.decoder._rv6_layer_u0 and all(torch.equal(a, b) for a, b in zip(U.core.decoder._rv6_layer_conf, S.core.decoder._rv6_layer_conf))


def test_parity_control_the_split_model_before_the_warm_start_does_not_match(rig):
    R, D, cfg, U, bt, fresh = rig["R"], rig["D"], rig["cfg"], rig["U"], rig["bt"], rig["fresh"]
    oU = R.forward(cfg, U, bt)
    assert D.digest(fresh) != D.digest(oU)                                                  # the parity above is not vacuous


def test_the_ddv2_chain_redrive_is_still_exact_on_the_split_model(rig):
    """The DDv2 binding re-drives `_decode_ctrl` pass by pass: parity_report must stay 0.0 on the split build."""
    R, D, cfg, S, bt = rig["R"], rig["D"], rig["cfg"], rig["S"], rig["bt"]
    V, dec, r = _pass_state(R, D, S, cfg, bt)
    rep = V.parity_report(dec, r)
    assert rep["ok"] and rep["n_wrong"] == 0 and rep["max_abs"] == 0.0


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 3. reachability and isolation                                                                                                               #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def _backward(R, cfg, m, bt):
    m.eval()
    torch.manual_seed(2)
    ph = bt["pose_hist"]
    for p in m.parameters():
        p.grad = None
    with torch.enable_grad():
        m.core.set_ego_window(ph, int(ph.shape[1]))
        out = m(bt["frames"], nav_cmd=bt["nav_cmd"], v0=bt["v0"], steps=cfg.core.decoder.diffusion_steps)
        (out["u0_hat"].pow(2).sum() + out["anchor_traj"].pow(2).sum()).backward()


def _g(m, name) -> float:
    p = dict(m.named_parameters())[name]
    return 0.0 if p.grad is None else float(p.grad.abs().sum())


def _trunk_name(m) -> str:
    return next(n for n, p in m.named_parameters() if n.startswith("core.encoder.") and p.dim() >= 2)


def test_reachability_every_gen_tensor_takes_a_nonzero_gradient_and_three_frozen_ones_read_exactly_zero(rig):
    from tanitad.refs import refcv10_rl as RL
    R, cfg, bt = rig["R"], rig["cfg"], rig["bt"]
    m = copy.deepcopy(rig["S"])
    gen = RL.freeze_all_but_gen(m)                                                          # what the trainer does: only gen is live
    assert gen == LITERAL_GEN
    _backward(R, cfg, m, bt)
    assert [n for n in gen if not _g(m, n) > 0.0] == []                                     # EVERY gen tensor
    trunk = _trunk_name(m)
    for n in (trunk,) + NAMED_FROZEN:                                                       # one trunk, one layer-(L-1), one rank tensor
        assert _g(m, n) == 0.0, n
    assert sum(1 for p in m.parameters() if p.grad is not None) == len(gen)


def test_reachability_the_zero_of_layers_below_and_of_rank_is_structural_not_just_requires_grad(rig):
    """With EVERY parameter live (requires_grad True), layers 0..L-1 (the per-layer query detach) and the rank copy (a parallel branch no emitted plan reads)
    still read exactly 0.0; the TRUNK does not (kv feeds the last layer): freezing it is what keeps it at 0.0, which is why the trainable-list check exists."""
    R, cfg, bt = rig["R"], rig["cfg"], rig["bt"]
    m = copy.deepcopy(rig["S"])
    for p in m.parameters():
        p.requires_grad_(True)
    _backward(R, cfg, m, bt)
    for n in NAMED_FROZEN:
        assert _g(m, n) == 0.0, n
    assert _g(m, "core.decoder.layers.1.mlp.2.weight") > 0.0                                # the control: the gen layer is live
    assert _g(m, _trunk_name(m)) > 0.0                                                      # MEASURED: reachable through kv, so it must be frozen explicitly


def test_isolation_one_pass_gen_moves_the_plan_not_the_confidence_and_rank_the_reverse():
    assert check_isolation() == []


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 4. the trainable list                                                                                                                        #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_gen_list_is_the_literal_and_the_optimiser_holds_exactly_it(rig):
    from tanitad.refs import refcv10_rl as RL
    m = copy.deepcopy(rig["S"])
    assert RL.gen_tensor_names(m) == LITERAL_GEN and len(LITERAL_GEN) == 27
    assert not set(RL.rank_tensor_names(m)) & set(LITERAL_GEN) and len(RL.rank_tensor_names(m)) == 25
    RL.freeze_all_but_gen(m)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    assert RL.optimizer_names(m, opt) == LITERAL_GEN
    assert RL.check_trainable(RL.optimizer_names(m, opt), m, LITERAL_GEN) == []
    assert RL.check_trainable(RL.trainable_names(m), m) == []


def test_a_list_missing_one_gen_tensor_fails_the_check_and_so_does_an_extra_one(rig):
    from tanitad.refs import refcv10_rl as RL
    m = copy.deepcopy(rig["S"])
    RL.freeze_all_but_gen(m)
    missing = "core.decoder.layers.1.film.to_scale_shift.bias"
    dict(m.named_parameters())[missing].requires_grad_(False)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    assert RL.check_trainable(RL.optimizer_names(m, opt), m, LITERAL_GEN) == ["gen tensor NOT trainable: " + missing]
    dict(m.named_parameters())[missing].requires_grad_(True)
    extra = "core.decoder.rl_rank.layer.mlp.2.weight"
    dict(m.named_parameters())[extra].requires_grad_(True)
    assert RL.check_trainable(RL.trainable_names(m), m, LITERAL_GEN) == ["trainable tensor outside the gen list: " + extra]


def test_the_list_of_an_unsplit_model_is_refused(rig):
    from tanitad.refs import refcv10_rl as RL
    with pytest.raises(RL.RlSplitError):
        RL.gen_tensor_names(rig["U"])


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 5. save -> rebuild from config -> strict load -> equal outputs (the rig), and the real eval loader                                          #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_a_saved_split_checkpoint_strict_loads_into_a_config_built_split_model_with_equal_outputs(rig, tmp_path):
    R, D, T, cfg, S, bt = rig["R"], rig["D"], rig["T"], rig["cfg"], rig["S"], rig["bt"]
    ck = tmp_path / "split.pt"
    torch.save({"model": S.state_dict(), "step": 0}, ck)
    cfg2, S2 = R.build(T, True, n_alloc=8, seed=3, extra_argv=SPLIT)                       # another init: only the checkpoint can make it equal
    D.open_model(S2, seed=9)
    res = S2.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    assert D.digest(R.forward(cfg, S, bt)) == D.digest(R.forward(cfg2, S2, bt))
    cfg3, U3 = R.build(T, True, n_alloc=8)                                                  # the unsplit build must REFUSE a split checkpoint (strict)
    with pytest.raises(RuntimeError, match="rl_rank"):
        U3.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=True)


TRAINER_PATH = STACK / "scripts" / "refc_v3_train.py"


def _loader_arm(T, d: Path, extra: list):
    import test_refcv7_eval_loader as EL                                                   # (inside: the mutation runner must import NO repo module at load time)
    import launch_gate as LG
    d.mkdir(parents=True, exist_ok=True)
    EL._synth_inputs(d)
    argv = EL._argv(d) + list(extra)
    cap = LG.run_trainer_until(T, LG.set_flag(argv, "--trunk-compile", None), "model")
    mt, at = cap["model"], cap["args"]
    ck = d / "ckpt.pt"
    torch.save({"model": mt.state_dict(), "step": 0}, ck)
    from test_refcv7_loader_aux_stamp import trainer_map_stamp, trainer_perception_stamp
    cfgd = EL._record(T, argv, refcv6_perception=trainer_perception_stamp(T, mt, at), map_hires=trainer_map_stamp(mt, at))
    return ck, cfgd, mt


def test_the_eval_loader_rebuilds_and_strict_loads_a_split_checkpoint_from_its_config(tmp_path, monkeypatch):
    import test_refcv7_eval_loader as EL
    T = EL._load_module("refc_v3_train_r10rl_split_loader_ref", TRAINER_PATH)
    for k in ("REFCV7_REPO", "REFCV7_KIT", "REFCV7_REMAP_OVERRIDES", "REFCV6_REMAP_OVERRIDES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("REFCV6_REPO", str(REPO))
    ck, cfgd, mt = _loader_arm(T, tmp_path / "on", SPLIT)
    assert mt.core.decoder.rl_rank is not None and any(k.startswith("core.decoder.rl_rank.") for k in torch.load(ck, weights_only=False)["model"])
    L = EL._load_module("refcv7_loader_r10rl_split_under_test", EL.LOADER_PATH)
    m, _c, _a, rec = L.build_model(cfgd, str(ck), device="cpu", strict=True, remap={})
    assert rec["declared_vs_built"]["mismatches"] == [] and rec["state_dict"]["missing"] == [] and rec["state_dict"]["unexpected"] == []
    assert m.core.decoder.rl_rank is not None and m.core.decoder.cfg.r10_rl_split is True
    sd0, sd1 = mt.state_dict(), m.state_dict()
    assert sorted(sd0) == sorted(sd1) and all(torch.equal(sd0[k].cpu(), sd1[k].cpu()) for k in sd0)
    from tanitad.refs import refc_v3 as v3
    assert rec["param_breakdown"]["rebuilt"] == {k: int(v) for k, v in v3.param_breakdown_v3(mt).items()}      # the loader's build has the trainer's exact capacity ledger (rank copy inside `core`)
    # CONTROL: the same loader on an UNSPLIT checkpoint builds no rank copy
    ck0, cfg0, mt0 = _loader_arm(T, tmp_path / "off", [])
    m0, _c0, _a0, rec0 = L.build_model(cfg0, str(ck0), device="cpu", strict=True, remap={})
    assert rec0["declared_vs_built"]["mismatches"] == [] and m0.core.decoder.rl_rank is None
    # the split checkpoint is NOT loadable by a config that lacks the flag (strict)
    cfg_noflag = dict(cfgd)
    cfg_noflag["argv"] = [a for a in cfgd["argv"] if a != "--r10-rl-split"]
    with pytest.raises((RuntimeError, SystemExit)):
        L.build_model(cfg_noflag, str(ck), device="cpu", strict=True, remap={})


def test_the_box_harness_replay_builds_the_split_from_the_same_config_pin(tmp_path_factory):
    """`g_box_overfit.TrainerAdapter._build_model` goes through `_pin_trainer_cfg` too: no attach call of its own, G-DVB clean, the same keys, every other init unchanged."""
    import test_g_box_overfit_near_lift as NL
    import launch_gate as LG
    import test_g_box_overfit_r10scr_build as BR
    d = tmp_path_factory.mktemp("gbo_r10rl_split")
    NL._synth_inputs(d)
    base = NL._argv(d) + BR.REFCV8
    T = NL._load("refc_v3_train_r10rl_split_gbo_ref", TRAINER_PATH)
    G = NL._load("g_box_overfit_r10rl_split_t", STACK / "scripts" / "g_box_overfit.py")
    m_on, ad_on = NL._harness_model(G, T, base + SPLIT)
    assert ad_on.dvb_mismatches == [] and m_on.core.decoder.rl_rank is not None
    G2 = NL._load("g_box_overfit_r10rl_split_off_t", STACK / "scripts" / "g_box_overfit.py")
    T2 = NL._load("refc_v3_train_r10rl_split_gbo_ref2", TRAINER_PATH)
    m_off, ad_off = NL._harness_model(G2, T2, base)
    assert ad_off.dvb_mismatches == [] and m_off.core.decoder.rl_rank is None
    d_on, d_off = LG.state_digests(m_on.state_dict()), LG.state_digests(m_off.state_dict())
    extra = sorted(set(d_on) - set(d_off))
    assert extra and all(k.startswith("core.decoder.rl_rank.") for k in extra) and sorted(set(d_off) - set(d_on)) == []
    assert [k for k in d_off if d_on[k] != d_off[k]] == []                                  # the deep copy draws no RNG: every other parameter is bit-identical
    sd = m_on.state_dict()
    for k in extra:                                                                        # and the fresh rank copy starts EQUAL to its gen original
        assert torch.equal(sd[k], sd[k.replace("core.decoder.rl_rank.layer.", "core.decoder.layers.%d." % (len(m_on.core.decoder.layers) - 1))
                                     .replace("core.decoder.rl_rank.adaln.", "core.decoder.adaln.%d." % (len(m_on.core.decoder.layers) - 1))
                                     .replace("core.decoder.rl_rank.r8_proj.", "core.decoder.r8_mod.proj.%d." % (len(m_on.core.decoder.layers) - 1))])


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 6. MUTATIONS                                                                                                                                 #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_mutation_control_the_unmutated_runner_is_green():
    assert _run("isolation", []) == [] and _run("parity", []) == [] and _run("noop", []) == []


def test_MUTATION_the_confidence_reattached_to_the_gen_copy_turns_isolation_RED():
    f = _run("isolation", [MUT_CONF])
    assert "the confidence MOVED when only gen weights were perturbed" in f
    assert "CONTROL: the confidence did not move when rank weights were perturbed" in f


def test_MUTATION_a_warm_start_skipping_one_tensor_turns_parity_RED():
    f = _run("parity", [MUT_SKIP])
    assert f and any("differs" in x for x in f)


def test_MUTATION_the_flag_defaulting_to_on_turns_the_noop_check_RED_on_both_defaults():
    f = _run("noop", [MUT_DEFAULT_ARGV])
    assert "--r10-rl-split defaults to ON" in f and any(x.startswith("the OFF forward digest differs from the unmodified tree's") for x in f)
    g = _run("noop", [MUT_DEFAULT_CFG])
    assert "DecoderConfig.r10_rl_split defaults to ON" in g


if __name__ == "__main__":
    _main(json.loads(sys.argv[1]))
