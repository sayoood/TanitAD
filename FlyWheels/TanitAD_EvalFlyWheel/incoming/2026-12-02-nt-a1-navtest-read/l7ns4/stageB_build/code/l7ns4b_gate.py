#!/usr/bin/env python3
"""l7ns4b_gate -- the L7-NS-4 Stage B launch-gate profiles and checks (MM decision 4b route): a module beside ``l7ns4_gate.py`` that IMPORTS its machinery and adds NEW profiles
``l7ns4-b-s0red`` (B-s0 + B-RED, one shared cache pass) and ``l7ns4-b-s1``.  ``stack/scripts/launch_gate.py`` is NOT edited (no existing fingerprint moves).

    python l7ns4b_gate.py run    --profile l7ns4-b-s0red --argv-file ARGV.json --commit <40-hex> --out-dir DIR [--key-file F]
    python l7ns4b_gate.py verify --token T.json --argv-file ARGV.json [--key-file F]
    python l7ns4b_gate.py exec   --token T.json --argv-file ARGV.json
    python l7ns4b_gate.py selftest

Checks: ARGV, G-HYG, G-DVB, G-LIVE (+ C-REACH zero controls and two mutations), G-CLOCK, G-EVAL, G-CKPT, G-PASS (C-PASS), G-SUITE.  Each has a DELIBERATE-REGRESSION arm that must FAIL; a regression
arm that passes means the check cannot see its defect and the gate FAILS (``l7ns4_gate.judge``).  The token binds the code tree of the whole ``code/`` directory (Stage A's files too).

Both gate modules need ``L7NS4_LAUNCH_GATE_DIR`` (no default; see l7ns4_gate._L).  Run ``selftest`` against the commit's own ``stack/scripts`` before a mint.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l7ns4_gate as G  # noqa: E402
import l7ns4_head as H  # noqa: E402
import l7ns4b_scoredec as SD  # noqa: E402
import l7ns4b_train as TB  # noqa: E402

CHECKS_B = ("G-HYG", "G-DVB", "G-LIVE", "G-CLOCK", "G-EVAL", "G-CKPT", "G-PASS", "G-SUITE")
SMOKE_TOKENS = 20
RECIPE_B = {"k-pick": "16", "k-train": "32", "m-grid": "0,0.02,0.05", "w-nc": "1", "w-dac": "1", "w-ttc": "1", "w-c": "1", "w-ep": "1", "w-ddc": "1", "gamma": "2", "lr-dec": "2e-5",
            "lr-head": "1e-3", "wd": "0.01", "warmup": "200", "batch-tokens": "8", "epochs": "3", "saved-steps": "0,625,1250,2500,5000,7500", "cand-dropout": "0.5", "hidden1": "512",
            "hidden2": "256", "head-dropout": "0.1", "rank-key": "sel_score_v3", "dec-heads": "8", "n-folds": "5"}


def profiles_b() -> dict:
    out = {}
    for name, arms, seed in (("l7ns4-b-s0red", "b-sub,b-red", 0), ("l7ns4-b-s1", "b-sub", 1)):
        out[name] = {"runner": "l7ns4b", "trainer": "l7ns4b_train.py", "arms": arms, "seed": seed, "expect": dict(RECIPE_B, arms=arms, seed=str(seed)),
                     "output_flags": ("--out",), "meta_required_flags": (), "required_checks": CHECKS_B}
    return out


# --------------------------------------------------------------------------------------------------------------------- argv
def parse_argv(argv: list):
    try:
        return TB.parser().parse_args(argv)
    except SystemExit:
        return None


def argv_reasons(prof: dict, argv: list) -> list:
    """Every lever NAMED in the argv (no enabling default exists), every value == the sealed recipe literal, no stray / smoke / token flag."""
    L = G._L()
    r = []
    flags = {f: v for f, v in L.flag_pairs(argv)}
    for lev in TB.LEVERS + TB.PATHS:
        if "--" + lev not in flags:
            r.append(f"lever --{lev} is not named in the argv")
    for f in flags:
        if f.lstrip("-") not in TB.LEVERS + TB.PATHS:
            r.append(f"flag {f} is not a declared Stage B flag (--token and --max-tokens are never part of a gated argv)")
    for lev, want in prof["expect"].items():
        got = (flags.get("--" + lev) or [None])[0]
        if got is not None and got != want:
            r.append(f"--{lev} {got} != the sealed recipe {want}")
    return r


# --------------------------------------------------------------------------------------------------------------------- fixtures (synthetic; the real path builds the same dict from prepare_b)
def tiny_scoredec(seed: int = 0, d: int = 16, heads: int = 2, n_layers: int = 2, gate: float = 0.5, grid=(12, 8)):
    """A fresh ScoreDec from the REAL classes at toy dims (gates set non-zero so every group is reachable, as A1's trained gates are)."""
    from tanitad.data.bev_raster import BEVGrid
    R = SD._refc()
    torch.manual_seed(seed)
    layers = torch.nn.ModuleList(R.CrossAttnLayer(d, heads, d, 2, cross_agent=True) for _ in range(n_layers))
    g = BEVGrid(x_fwd_m=grid[0] * 0.5, y_half_m=grid[1] * 0.25, cell_m=0.5)
    for ly in layers:
        ly.bev_wp = R.bevc.BEVWaypointSampler(R.bevc.BEVCouplingConfig(enable=True, d_model=d, d_bev=6, n_points=4, grid=g))
        with torch.no_grad():
            ly.agent_gate.fill_(gate)
            ly.bev_wp.gate.fill_(gate)
    r8 = R.r8c.PerCandidateModulation(n_layers, d, 5)
    ada = torch.nn.ModuleList(R._rv6.AdaLNModulation(d, d, zero_init=False) for _ in range(n_layers))
    with torch.no_grad():
        for p in r8.proj:
            p.weight.normal_(0, 0.1)
            p.bias.normal_(0, 0.1)
    return SD.ScoreDec(torch.nn.Linear(8, d), R.rs.build_time_mlp(d), layers, r8, ada)


class SynthReader:
    """Stand-in for ``CacheReader`` with the same ``get`` contract (tests / the C-PASS fixture): ``n`` tokens, K=6 candidates, toy scene."""

    def __init__(self, n=16, k=6, d=16, seed=0, n_feat=21, grid=(12, 8)):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
        self.t = {"kv": r(n, 5, d), "cond": r(n, d), "agents": r(n, 3, d), "agent_pad": torch.zeros(n, 3, dtype=torch.bool), "bev": r(n, 6, *grid), "phi32": r(n, k, 5),
                  "x32": r(n, k, 4, 2) * 3, "t": torch.full((n, 1), 0.0), "X32": r(n, k, n_feat)}
        self.tokens = [f"tok{i}" for i in range(n)]

    def __len__(self):
        return len(self.tokens)

    def get(self, ix, fields=None):
        ix = torch.as_tensor(np.asarray(ix), dtype=torch.long)
        return {k: v[ix] for k, v in self.t.items() if fields is None or k in fields}


def toy_cfg(**over) -> TB.BCfg:
    d = dict(arms=("b-sub",), seed=0, k_pick=3, k_train=6, m_grid=(0.0, 0.02), w_nc=1.0, w_dac=1.0, w_ttc=1.0, w_c=1.0, w_ep=1.0, w_ddc=1.0, gamma=2.0, lr_dec=2e-5, lr_head=1e-3,
             wd=0.01, warmup=2, batch_tokens=4, epochs=1, saved_steps=(0, 2, 4), cand_dropout=0.5, hidden1=16, hidden2=8, head_dropout=0.1, rank_key="sel_score_v3", dec_heads=2,
             n_folds=5)
    d.update(over)
    return TB.BCfg.from_dict(d)


def toy_data(n=20, k=6, n_feat=21, seed=0, d=16, heads=2, cfg: TB.BCfg | None = None) -> dict:
    """The fixture dict every check takes.  X32's last 24... columns are the q block: ``q_cols = slice(5, n_feat)`` (5 'fan' columns | q of width n_feat - 5 == d + ... see below)."""
    rd = SynthReader(n, k, d, seed, n_feat=n_feat)
    rng = np.random.default_rng(seed)
    Y = np.zeros((n, k, 7), np.float32)
    for j in range(5):
        Y[..., j] = (rng.random((n, k)) > 0.4).astype(np.float32)
    Y[..., 3] = 1.0
    Y[..., 4] = rng.random((n, k)).astype(np.float32)
    Y[..., 5] = rng.integers(0, 3, (n, k)) / 2.0
    Y[..., 6] = H.expected_pdms(Y[..., :5])
    fold = (np.arange(n) % 5).astype(np.int64)
    return dict(reader=rd, fold=fold, Ytr={"b-sub": Y, "b-red": Y[np.roll(np.arange(n), 1)]}, Ytrue=Y, valid=np.ones((n, k), bool), own_pos=np.zeros(n, np.int64),
                X_all=rd.t["X32"].numpy().copy(), q_cols=slice(5, n_feat), make_score_dec=lambda: tiny_scoredec(0, d, heads), cfg=cfg or toy_cfg())


# --------------------------------------------------------------------------------------------------------------------- checks
def check_hyg(cfg_dict: dict, *, lax: bool = False) -> dict:
    ev = {"check": "G-HYG", "status": "PASS", "reasons": []}
    cls = TB.BCfg
    from_dict = cls.from_dict
    if lax:
        names = {f.name for f in dataclasses.fields(cls)}

        def from_dict(d):  # noqa: F811
            return cls(**{k: (tuple(v) if k in ("arms", "m_grid", "saved_steps") else v) for k, v in d.items() if k in names})
    cfg = from_dict(cfg_dict)
    for probe in ({**cfg_dict, "bogus": 1}, {k: v for k, v in cfg_dict.items() if k != "lr_dec"}):
        try:
            from_dict(probe)
            G._fail(ev, f"from_dict accepted {sorted(set(probe) ^ set(cfg_dict))}")
        except (ValueError, TypeError):
            pass
    try:
        setattr(cfg, "bogus", 1)
        G._fail(ev, "an undeclared attribute could be set on a BCfg instance")
    except (AttributeError, TypeError, dataclasses.FrozenInstanceError):
        pass
    return ev


def check_dvb(cfg: TB.BCfg, data: dict, prof: dict, expect_override: dict | None = None) -> dict:
    """Every argv lever == the value of the object BUILT from it (optimiser groups, head dims, loss weights, schedule, dropout rate, decoder heads, folds) == the sealed literal."""
    ev = {"check": "G-DVB", "status": "PASS", "reasons": [], "built": {}}
    exp = dict(prof["expect"], **(expect_override or {}))
    sd = data["make_score_dec"]()
    qn = data["X_all"].shape[-1] - data["q_cols"].start
    model = TB.BModel(cfg, sd, np.zeros(data["X_all"].shape[-1], np.float32), np.ones(data["X_all"].shape[-1], np.float32), data["q_cols"])
    opt = TB.make_optimizer(cfg, model)
    hd = model.head
    keep = TB.cand_keep_mask(0, 0, 4000, cfg.k_train, cfg.cand_dropout)
    built = {"lr_dec": opt.param_groups[0]["lr"], "lr_head": opt.param_groups[1]["lr"], "wd": opt.param_groups[0]["weight_decay"], "betas": list(opt.param_groups[0]["betas"]),
             "hidden1": hd.net[1].out_features, "hidden2": hd.net[4].out_features, "head_dropout": hd.net[3].p, "n_out": hd.last.out_features, "k_pick": cfg.k_pick,
             "k_train": cfg.k_train, "m_grid": list(cfg.m_grid), "batch_tokens": cfg.batch_tokens, "epochs": cfg.epochs, "saved_steps": list(cfg.saved_steps), "gamma": cfg.gamma,
             "rank_key": cfg.rank_key, "dec_heads": sd.layers[0].cross.num_heads, "n_folds": cfg.n_folds, "arms": ",".join(cfg.arms), "seed": cfg.seed, "q_width": qn,
             "dropped_fraction": round(float(1.0 - keep.float().mean()), 3), "warm_at_0": TB.warm_scale(0, cfg.warmup), "warm_at_warmup": TB.warm_scale(cfg.warmup - 1, cfg.warmup),
             "stream_steps_per_20000": cfg.total_steps(20000)}
    ev["built"] = built
    want = {"lr_dec": float(exp["lr-dec"]), "lr_head": float(exp["lr-head"]), "wd": float(exp["wd"]), "betas": [0.9, 0.999], "hidden1": int(exp["hidden1"]), "hidden2": int(exp["hidden2"]),
            "head_dropout": float(exp["head-dropout"]), "n_out": 6, "k_pick": int(exp["k-pick"]), "k_train": int(exp["k-train"]), "m_grid": [float(x) for x in exp["m-grid"].split(",")],
            "batch_tokens": int(exp["batch-tokens"]), "epochs": int(exp["epochs"]), "saved_steps": [int(x) for x in exp["saved-steps"].split(",")], "gamma": float(exp["gamma"]),
            "rank_key": exp["rank-key"], "dec_heads": int(exp["dec-heads"]), "n_folds": int(exp["n-folds"]), "arms": exp["arms"], "seed": int(exp["seed"])}
    for k, v in want.items():
        if built[k] != v:
            G._fail(ev, f"built {k} = {built[k]} != declared {v}")
    if abs(built["dropped_fraction"] - float(exp["cand-dropout"])) > 0.03:
        G._fail(ev, f"candidate dropout drops {built['dropped_fraction']} of the candidates, declared {exp['cand-dropout']}")
    if built["warm_at_0"] != 1.0 / int(exp["warmup"]) or built["warm_at_warmup"] != 1.0:
        G._fail(ev, f"the warm-up schedule reads {built['warm_at_0']} at step 0 / {built['warm_at_warmup']} at step warmup-1, declared {exp['warmup']} steps")
    if built["stream_steps_per_20000"] != int(exp["epochs"]) * int(np.ceil(20000 / int(exp["batch-tokens"]))):
        G._fail(ev, "the stream length is not epochs x ceil(20000 / batch_tokens)")
    g = torch.Generator().manual_seed(0)
    logits, Y = torch.randn(4, 3, 6, generator=g), torch.rand(4, 3, 7, generator=g)
    total, per = H.head_loss(cfg.head_cfg(), logits, Y, torch.ones(4, 3))
    w = {t: float(exp[f"w-{t}"]) for t in H.TERMS}
    if abs(float(total) - float(sum(w[t] * per[t] for t in H.TERMS))) > 1e-6:
        G._fail(ev, "the built loss is not the sum of the declared weights x terms")
    return ev


def live_probe(cfg: TB.BCfg, data: dict, *, loss_fn=None, detach_between: bool = False, no_dropout: bool = False) -> dict:
    """One real-data (or fixture) smoke through the ACTUAL trainer step.  Judges: every per-term loss finite > 0; EVERY ``score_dec`` group and EVERY head parameter a finite non-zero gradient;
    every head output row non-zero; the ZERO controls (the source decoder A1 was copied from holds no gradient and no optimiser state; the cached scene tensors and the feature matrix are
    non-grad leaves; DROPPED candidates' input waypoints receive an EXACTLY 0.0 gradient while kept ones do not; DDC receives exactly 0.0 through the pick path)."""
    ev = {"check": "G-LIVE", "status": "PASS", "reasons": []}
    rec = {}
    reader, fold, valid = data["reader"], data["fold"], data["valid"]
    n = min(len(valid), max(8, cfg.batch_tokens))
    keep = TB.cand_keep_mask(cfg.seed, 0, n, cfg.k_train, 0.0 if no_dropout else cfg.cand_dropout)
    src = data["make_score_dec"]()
    src_before = SD.digest_tensors(src.state_dict())
    md = TB.BModel(cfg, copy.deepcopy(src), data["X_all"][:n][valid[:n]].mean(0), data["X_all"][:n][valid[:n]].std(0), data["q_cols"])
    md.detach_between = detach_between
    opt = TB.make_optimizer(cfg, md)
    scene = {k: v.clone() for k, v in reader.get(np.arange(n)).items()}
    scene["x32"].requires_grad_(True)
    md.train()
    torch.manual_seed(0)
    logits = md(scene)
    v = torch.as_tensor(valid[:n], dtype=torch.float32) * keep.float()
    lf = loss_fn or H.head_loss
    loss, per = lf(cfg.head_cfg(), logits, torch.as_tensor(data["Ytr"][cfg.arms[0]][:n], dtype=torch.float32), v)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    ev["terms"] = {k: float(x.detach()) for k, x in per.items()}
    for t, x in ev["terms"].items():
        if not (np.isfinite(x) and x > 0):
            G._fail(ev, f"loss term {t} = {x}")
    if set(per) != set(H.TERMS):
        G._fail(ev, f"the loss carries terms {sorted(per)}, declared {list(H.TERMS)}")
    gabs = {nm: (float(p.grad.abs().sum()) if p.grad is not None else None) for nm, p in md.named_parameters()}
    grp = {}
    for nm, gv in gabs.items():
        key = nm.split(".")[0] + "." + (nm.split(".")[1] if nm.split(".")[1] in ("layers", "adaln", "r8_mod") else "")
        key = ".".join(nm.split(".")[:3]) if nm.startswith("score_dec.layers") or nm.startswith("score_dec.adaln") else ".".join(nm.split(".")[:2])
        grp.setdefault(key, []).append(gv)
    ev["group_grad"] = {k: [None if x is None else round(x, 8) for x in v_][:3] for k, v_ in grp.items()}
    for nm, gv in gabs.items():
        if gv is None or not np.isfinite(gv) or gv == 0.0:
            G._fail(ev, f"parameter {nm}: gradient {gv}")
    rowg = [float(x) for x in md.head.last.weight.grad.abs().sum(1)]
    ev["row_grad"] = rowg
    for j, x in enumerate(rowg):
        if not x > 0.0:
            G._fail(ev, f"head output row {j} ({H.TERMS[j]}) has gradient {x}: its loss term never reaches the head")
    gx = scene["x32"].grad
    if gx is None:
        G._fail(ev, "the emitted-fan waypoints receive no gradient at all")
    else:
        gk = gx.abs().sum((-1, -2))
        dropped, kept = ~keep, keep
        ev["dropped_rows"], ev["kept_rows"] = int(dropped.sum()), int(kept.sum())
        if dropped.any() and float(gk[dropped].abs().max()) != 0.0:
            G._fail(ev, f"a DROPPED candidate's waypoints receive gradient {float(gk[dropped].abs().max())} (must read EXACTLY 0.0)")
        if not dropped.any():
            G._fail(ev, "no candidate was dropped: candidate dropout is not reaching the loss")
        if not float(gk[kept].max()) > 0.0:
            G._fail(ev, "kept candidates' waypoints receive no gradient")
    if SD.digest_tensors(src.state_dict()) != src_before or any(p.grad is not None for p in src.parameters()):
        G._fail(ev, "the SOURCE decoder (A1's copy origin) changed or received a gradient")
    ids = {id(p) for g in opt.param_groups for p in g["params"]}
    if ids & {id(p) for p in src.parameters()}:
        G._fail(ev, "a source-decoder parameter is in the optimiser")
    if any(len(opt.state[p]) for p in src.parameters()):
        G._fail(ev, "a source-decoder parameter holds optimiser state")
    for k in ("kv", "cond", "agents", "bev", "phi32", "X32"):
        if scene[k].requires_grad or scene[k].grad is not None:
            G._fail(ev, f"cached tensor {k} is not a non-grad leaf")
    lg = md(reader.get(np.arange(n)))
    lg.retain_grad()
    S = H.expected_pdms(torch.sigmoid(lg)[..., :5])
    S.sum().backward()
    ddc = float(lg.grad[..., 5].abs().sum())
    ev["ddc_pick_grad"] = ddc
    if ddc != 0.0:
        G._fail(ev, f"the DDC logit receives gradient {ddc} through the pick path (must read EXACTLY 0.0)")
    return ev


def eval_check(cfg: TB.BCfg, data: dict, perturb: bool = False) -> dict:
    """G-EVAL: the READER's loader (torch.load of the saved file -> BModel.load_state_dict -> predict_scores) reproduces the trainer's own in-memory prediction BIT-EXACT."""
    ev = {"check": "G-EVAL", "status": "PASS", "reasons": []}
    c1 = dataclasses.replace(cfg, saved_steps=(0, 1), epochs=1)
    saved = TB.train_models(c1, data["reader"], data["fold"], data["Ytr"], data["valid"], data["make_score_dec"], data["X_all"], data["q_cols"], n_steps=1, only_models={"b-sub": [c1.n_folds]})
    st = saved["b-sub"][c1.n_folds][1]
    rows = data["X_all"][data["valid"]]
    mu_sd = (rows.mean(0), rows.std(0))
    ix = np.arange(min(8, len(data["valid"])))
    a = TB.predict_scores(c1, st, data["make_score_dec"], mu_sd, data["q_cols"], data["reader"], ix)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "m.pt")
        torch.save(st, p)
        back = torch.load(p)
    if perturb:
        k = next(k for k in back if back[k].dtype.is_floating_point and k.startswith("head.net"))
        back[k] = back[k] + 1e-3
    b = TB.predict_scores(c1, back, data["make_score_dec"], mu_sd, data["q_cols"], data["reader"], ix)
    ev["S_bit_exact"] = bool(np.array_equal(a, b))
    if not ev["S_bit_exact"]:
        G._fail(ev, "the reader's rebuilt model does not reproduce the trainer's predictions bit-exact")
    return ev


def ckpt_check(cfg: TB.BCfg, data: dict, perturb: bool = False) -> dict:
    ev = {"check": "G-CKPT", "status": "PASS", "reasons": []}
    c1 = dataclasses.replace(cfg, saved_steps=(0, 1, 2), epochs=1)
    saved = TB.train_models(c1, data["reader"], data["fold"], data["Ytr"], data["valid"], data["make_score_dec"], data["X_all"], data["q_cols"], n_steps=2, only_models={"b-sub": [0]})
    with tempfile.TemporaryDirectory() as td:
        for step, st in saved["b-sub"][0].items():
            p = os.path.join(td, f"s{step}.pt")
            torch.save(st, p)
            back = torch.load(p)
            if perturb:
                k = next(iter(back))
                back[k] = back[k] + 1e-6 if back[k].dtype.is_floating_point else back[k]
            for k in st:
                if st[k].numpy().tobytes() != back[k].numpy().tobytes():
                    G._fail(ev, f"step {step}: {k} differs after a save/load round trip")
                    return ev
    return ev


def pass_check(cfg: TB.BCfg, data: dict, regression: bool = False, n_steps: int = 2) -> dict:
    """G-PASS (= control C-PASS): ONE pass serving the 5 fold models + the full model is BIT-IDENTICAL, parameter by parameter, to N separate runs on the same stream; the regression
    (a fold model also updating on its own held-out fold) must make it RED."""
    ev = {"check": "G-PASS", "status": "PASS", "reasons": []}
    c = dataclasses.replace(cfg, arms=("b-sub",), saved_steps=(n_steps,), epochs=1)
    args = (data["reader"], data["fold"], data["Ytr"], data["valid"], data["make_score_dec"], data["X_all"], data["q_cols"])
    one = TB.train_models(c, *args, n_steps=n_steps, same_pass_regression=regression)["b-sub"]
    for m in range(c.n_folds + 1):
        sep = TB.train_models(c, *args, n_steps=n_steps, only_models={"b-sub": [m]})["b-sub"][m]
        for k, v in sep[n_steps].items():
            if v.numpy().tobytes() != one[m][n_steps][k].numpy().tobytes():
                G._fail(ev, f"model {m}: parameter {k} differs between the shared pass and its separate run")
                break
    return ev


def clock_check(data_clock: dict, shifted: bool = False) -> dict:
    """G-CLOCK: Stage A's exact form (fan / q / label-file tokens agree in order; seeds agree) PLUS the cache's own token order (``tokens_cache``)."""
    ev = G.clock_check(**{k: v for k, v in data_clock.items() if k != "tokens_cache"}, shifted=shifted)
    tc = [str(t) for t in data_clock.get("tokens_cache", [])]
    tf = [str(t) for t in data_clock["tokens_fan"]]
    if shifted:
        tc = tc[-1:] + tc[:-1]
    if tc != tf:
        G._fail(ev, f"the cache's token order differs from the fan's on {sum(a != b for a, b in zip(tc, tf)) + abs(len(tc) - len(tf))} of {len(tf)} tokens")
    return ev


# --------------------------------------------------------------------------------------------------------------------- orchestration
def real_data(ns, cfg: TB.BCfg) -> dict:
    a2 = argparse.Namespace(**vars(ns))
    P = TB.prepare_b(a2, cfg, SMOKE_TOKENS)
    template = SD.ScoreDec.from_checkpoint(ns.a1_ckpt, n_heads=cfg.dec_heads)
    n = min(100, len(P["tokens"]))
    B = P["B"]
    ref = os.environ.get("L7NS4_BANKED_FAN", "C:/Users/Admin/l7ns2_work/fans/bank/fan_R8_LEGAL.npz")
    ref_seeds = np.load(ref)["seed"][:n] if os.path.exists(ref) else None
    return dict(reader=P["reader"], fold=P["fold"], Ytr=P["Ytr"], Ytrue=P["Ytrue"], valid=P["valid"], own_pos=P["own_pos"], X_all=P["X_all"], q_cols=P["q_cols"],
                make_score_dec=lambda: copy.deepcopy(template), cfg=cfg,
                clock=dict(tokens_fan=list(B["side"]["tokens"][:n]), tokens_q=list(B["side"]["qtok"][:n]),
                           tokens_lab=[str(np.load(os.path.join(ns.bank_scores, f"{t}.npz"), allow_pickle=False)["token"]) for t in B["side"]["tokens"][:n]],
                           seeds=np.asarray(B["fan"]["seed"])[:n], ref_seeds=ref_seeds, traj=np.asarray(B["fan"]["anchor_traj"])[:n], ep=B["L"][:n, :, 4],
                           tokens_cache=list(P["reader"].tokens[:n])))


def run_checks(prof: dict, argv: list, tests_dir: str, py: str, data: dict | None = None) -> dict:
    ns = parse_argv(argv)
    if ns is None:
        return {"ARGV": {"check": "ARGV", "status": "FAIL", "reasons": ["the argv does not parse with the Stage B trainer's parser (a lever is missing)"]}}
    cfg = TB.cfg_from_args(ns)
    if data is None:
        data = real_data(ns, cfg)
    cfg_dict = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
    out = {"ARGV": {"check": "ARGV", "status": "PASS" if not argv_reasons(prof, argv) else "FAIL", "reasons": argv_reasons(prof, argv)}}
    out["G-HYG"], out["G-HYG/regression"] = check_hyg(cfg_dict), check_hyg(cfg_dict, lax=True)
    out["G-DVB"], out["G-DVB/regression"] = check_dvb(cfg, data, prof), check_dvb(cfg, data, prof, {"lr-dec": "5e-2"})
    out["G-LIVE"] = live_probe(cfg, data)
    # three deliberate regressions, each must go RED: the DAC loss line deleted, A1's cascade detach re-added, candidate dropout deleted
    out["G-LIVE/regression"] = live_probe(cfg, data, loss_fn=G.loss_without_dac)
    out["G-LIVE/regression_detach"] = live_probe(cfg, data, detach_between=True)
    out["G-LIVE/regression_nodropout"] = live_probe(cfg, data, no_dropout=True)
    out["G-CLOCK"], out["G-CLOCK/regression"] = clock_check(data["clock"]), clock_check(data["clock"], shifted=True)
    out["G-EVAL"], out["G-EVAL/regression"] = eval_check(cfg, data), eval_check(cfg, data, perturb=True)
    out["G-CKPT"], out["G-CKPT/regression"] = ckpt_check(cfg, data), ckpt_check(cfg, data, perturb=True)
    out["G-PASS"], out["G-PASS/regression"] = pass_check(cfg, data), pass_check(cfg, data, regression=True)
    out["G-SUITE"], out["G-SUITE/regression"] = G.suite_check(tests_dir, py), G.suite_check(tests_dir, py, inject_failure=True)
    return out


def mint(profile: str, argv: list, commit: str, out_dir: str, key_file: str | None, tests_dir: str, py: str, data: dict | None = None) -> tuple:
    L = G._L()
    prof = profiles_b()[profile]
    evs = run_checks(prof, argv, tests_dir, py, data)
    verdict, reasons = G.judge(evs)
    gin = {}
    man = L.data_manifest(argv, prof, [], gin)
    reasons += L.data_manifest_problems(man)
    if reasons:
        verdict = "FAIL"
    key = L.load_key(key_file, create=True)
    binding = {"profile": profile, "commit": commit, "tree_sha256": G.code_tree_digest(), "argv_sha256": L.argv_sha256(argv), "argv": list(argv), "trainer": prof["trainer"],
               "gate_inputs": gin, "data": man, "data_sha256": L.sha256_bytes(L.canonical_json(man)), "runner": "l7ns4b"}
    token = {"schema": L.GATE_SCHEMA, "kind": "launch-gate-token", "verdict": verdict, "binding": binding,
             "checks": L.scrub({k: {"status": v["status"], "reasons": v.get("reasons", [])[:6]} for k, v in evs.items()}), "reasons": L.scrub(reasons),
             "gate_sha256": L.sha256_file(os.path.join(HERE, "l7ns4b_gate.py")), "host": L._host(), "created_utc": L.utc_now(), "key_id": L.key_id(key)}
    token["hmac_sha256"] = L.sign(token, key)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{verdict}_{profile}_{commit[:12]}.json")
    L.write_json(path, token)
    L.write_json(os.path.join(out_dir, f"evidence_{profile}.json"), {k: dict(v) for k, v in evs.items()})
    return verdict, path, reasons


def verify_b(token_path: str, argv: list, key_file: str | None = None) -> tuple:
    """Every field the token binds is RE-MEASURED here: signature, verdict, profile (a Stage B one), argv, code tree, data fingerprints."""
    L = G._L()
    reasons = []
    try:
        tok = L.read_json(token_path)
        key = L.load_key(key_file, create=False)
    except Exception as e:                                           # noqa: BLE001
        return False, [f"{type(e).__name__}: {e}"], {}
    b = tok.get("binding") or {}
    if tok.get("kind") != "launch-gate-token" or tok.get("schema") != L.GATE_SCHEMA:
        reasons.append("not a launch-gate token")
    if not L.signature_ok(tok, key):
        reasons.append("HMAC does not verify")
    if tok.get("verdict") != "PASS":
        reasons.append(f"verdict {tok.get('verdict')!r}, not PASS")
    prof = profiles_b().get(str(b.get("profile")))
    if prof is None or b.get("runner") != "l7ns4b":
        reasons.append(f"profile {b.get('profile')!r} is not an l7ns4b profile")
        return False, reasons, {}
    if b.get("argv_sha256") != L.argv_sha256(argv) or b.get("argv") != argv:
        reasons.append("argv differs from the gated argv")
    if b.get("tree_sha256") != G.code_tree_digest():
        reasons.append("the l7ns4 code tree differs from the gated tree")
    man = L.data_manifest(argv, prof, [], b.get("gate_inputs") or {})
    bad = [k for k in sorted(set(man) | set(b.get("data") or {})) if k not in man or k not in (b.get("data") or {}) or L.fp_key(man[k]) != L.fp_key(b["data"][k])]
    if bad:
        reasons.append(f"data differs from the gated data on {bad[:6]}")
    return not reasons, reasons, {"binding": {k: b.get(k) for k in ("profile", "commit", "tree_sha256", "argv_sha256")}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "verify", "exec", "selftest"))
    ap.add_argument("--profile", default="")
    ap.add_argument("--argv-file", default="")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--token", default="")
    ap.add_argument("--key-file", default=None)
    ap.add_argument("--tests-dir", default=os.path.join(HERE, "..", "tests"))
    ap.add_argument("--py", default=sys.executable)
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        G._L()
        print("ZZL7NS4BGATE-IMPORT-OK")
        return 0
    L = G._L()
    av = L.load_argv_file(a.argv_file)
    if a.cmd == "run":
        v, path, reasons = mint(a.profile, av, a.commit, a.out_dir, a.key_file, a.tests_dir, a.py)
        for r in reasons:
            print("REASON:", r)
        print(f"ZZL7NS4BGATE-{v}ZZ {path}")
        return 0 if v == "PASS" else 1
    ok, reasons, _ = verify_b(a.token, av, a.key_file)
    for r in reasons:
        print("REFUSED:", r)
    print("ZZL7NS4BGATE-" + ("MATCH" if ok else "REFUSED") + "ZZ")
    if a.cmd == "verify" or not ok:
        return 0 if ok else 5
    return subprocess.call([a.py, os.path.join(HERE, "l7ns4b_train.py")] + av + ["--token", a.token])


if __name__ == "__main__":
    sys.exit(main())
