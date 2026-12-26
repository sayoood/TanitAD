#!/usr/bin/env python3
"""LEVEL 2 controls that can be run without a training launch (PREREG_LEVEL2.md section 6).  Each returns a dict with `pass` and the raw fields it judged; `regress` is the gate's
deliberate-regression arm, which must turn the control RED.  Tiny and CPU in the tests; `python l2_controls.py pass ...` runs CTRL-PASS on the real C1 + the first 16 sorted pool tokens (needs a GPU or a no-training CPU window).

  ctrl_pass     one shared trunk pass with N scorer copies == N separate runs, bit-identical parameters, on a 2-step 16-token fixture  (regress l2_fold_leak -> RED)
  ctrl_step0    at step 0 every model's logits equal C1's own score_trajectories (identity at init)
  ctrl_frozen   trunk state sha256 before == after; no trunk parameter in any optimiser; trunk gradient exactly 0.0; ZG: non-zero exp_avg on every trainable parameter
  ctrl_red      the label derangement has no fixed point
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_common as C  # noqa: E402
import l2_train as T  # noqa: E402
import numpy as np  # noqa: E402


def make_fixture(model, n_tokens: int = 16, seed: int = 123, n_folds: int = C.N_FOLDS):
    """Synthetic tokens for a tiny model: images [n,4,3,H,W], props [n,64,20,3], tracked-like labels [n,64,6] (0/0.5/1 and a soft EP), folds i % n_folds."""
    import torch
    g = np.random.default_rng(seed)
    H, W = model.cfg.img_h, model.cfg.img_w
    img = torch.from_numpy(g.random((n_tokens, model.cfg.n_cameras, 3, H, W), dtype=np.float32))
    props = g.normal(0, 1.0, (n_tokens, C.N_PROP, 20, 3)).astype(np.float32)
    Y = g.choice([0.0, 1.0], size=(n_tokens, C.N_PROP, C.N_OUT)).astype(np.float32)
    Y[..., 0] = g.choice([0.0, 0.5, 1.0], size=(n_tokens, C.N_PROP))
    Y[..., 2] = g.random((n_tokens, C.N_PROP)).astype(np.float32)
    fold = np.arange(n_tokens) % n_folds
    return img, props, Y, fold


def run_shared(model, fixture, *, arms=("s0", "red"), steps=2, batch=8, seed=0, lr=5e-5, warmup=50, wd=0.01, gamma=2.0, regress=None, red_seed=C.RED_SEED, device="cpu"):
    """The shared pass over the fixture.  -> (trainer, plan, per-arm label arrays)."""
    import torch
    img, props, Y, fold = fixture
    Yarm = {}
    for a in arms:
        Yarm[a] = T.red_labels(Y, red_seed, regress)[0] if C.ARMS[a]["red"] else Y
    tr = T.L2Trainer(model, arms, lr=lr, warmup=warmup, weight_decay=wd, gamma=gamma, regress=regress, device=device)
    plan = T.batch_plan(len(Y), batch, steps, seed)
    props_t, fold_t = torch.from_numpy(props), torch.from_numpy(fold)
    Y_t = {k: torch.from_numpy(v) for k, v in Yarm.items()}
    for u in range(steps):
        idx = torch.from_numpy(plan[u])
        T.shared_step(model, tr, u, img[idx], None, props_t[idx], {k: v[idx] for k, v in Y_t.items()}, fold_t[idx], device=device, regress=regress)
    return tr, plan, Yarm


def ctrl_pass(model, *, regress=None, n_tokens=16, steps=2, batch=8, arms=("s0", "red"), seed=0, device="cpu", lr=5e-5, warmup=50, wd=0.01, gamma=2.0) -> dict:
    """PREREG 6 CTRL-PASS.  The shared pass (under `regress`) against N INDEPENDENT single-model runs (reference_single_run: its own trunk pass, its own optimiser, written apart from L2Trainer)."""
    import torch
    fixture = make_fixture(model, n_tokens)
    img, props, Y, fold = fixture
    tr, plan, Yarm = run_shared(model, fixture, arms=arms, steps=steps, batch=batch, seed=seed, regress=regress, device=device, lr=lr, warmup=warmup, wd=wd, gamma=gamma)
    mism, n_eq = [], 0
    for k in tr.keys:
        arm, m = k.split("/")
        mk = "full" if m == "full" else int(m[1:])
        ref = T.reference_single_run(model, arm, mk, steps=steps, plan=plan, get_inputs=lambda idx: (img[torch.from_numpy(idx)], None), Y_arm=Yarm[arm], tok_fold_all=fold,
                                     pool_props=props, lr=lr, warmup=warmup, weight_decay=wd, gamma=gamma, device=device)
        got = tr.scorers[k].state_dict()
        same = all(torch.equal(got[n], ref[n]) for n in ref)
        n_eq += int(same)
        if not same:
            mism.append(k)
    return {"pass": not mism, "n_models": len(tr.keys), "n_bit_identical": n_eq, "mismatched_models": mism, "steps": steps, "tokens": n_tokens, "arm": regress}


def ctrl_step0(model, *, n_tokens: int = 4, arms=("s0", "s1", "red"), tol: float = 1e-5) -> dict:
    """PREREG 6 CTRL-STEP0: every freshly built model IS C1's scorer (parameters EXACTLY equal to C1's score_q_mlp / score_dec / score_head: alignment-independent) and its logits equal C1's own
    `score_trajectories` to float rounding (`tol`: two module objects holding identical weights may take different oneDNN code paths; the card's own tolerance for the on-the-fly input is 0.01)."""
    import torch
    fixture = make_fixture(model, n_tokens)
    img, props, _, _ = fixture
    tr = T.L2Trainer(model, arms, lr=5e-5, warmup=50, weight_decay=0.01, gamma=2.0)
    c1 = {f"{m}.{n}": p for m in C.SCORER_MODULES for n, p in getattr(model, m).state_dict().items()}
    worst, pdiff = 0.0, 0.0
    with torch.no_grad():
        ctx = C.trunk_visual_ctx(model, img).float()
        ref = model.score_trajectories(torch.from_numpy(props), ctx)
        for k, sc in tr.scorers.items():
            sc.eval()
            worst = max(worst, float((sc(torch.from_numpy(props), ctx) - ref).abs().max()))
            pdiff = max(pdiff, max(float((v - c1[n]).abs().max()) for n, v in sc.state_dict().items()))
    return {"pass": bool(pdiff == 0.0 and worst <= tol), "max_abs_param_diff": pdiff, "max_abs_diff": worst, "n_models": len(tr.keys), "tol": tol}


def ctrl_frozen(model, *, steps: int = 2, regress=None, arms=("s0",), n_tokens: int = 16) -> dict:
    """PREREG 6 CTRL-FROZEN: (1) trunk state sha256 before == after; (2) the optimisers hold no trunk parameter; (3) the trunk's gradient is exactly 0.0 (none allocated);
    (4) ZG: every trainable parameter of every model has a non-zero exp_avg."""
    before = C.state_sha256(model)
    fixture = make_fixture(model, n_tokens)
    tr, _, _ = run_shared(model, fixture, arms=arms, steps=steps, regress=regress)
    after = C.state_sha256(model)
    tg = T.trunk_grad_abs(model)
    zg = tr.zero_gradient_probe()
    n_trunk_in_opt = T._opt_ids_in(tr, model)
    for p in model.parameters():
        p.grad = None
        p.requires_grad_(False)
    ok = bool(before == after and n_trunk_in_opt == 0 and tg == 0.0 and zg["all_nonzero"])
    return {"pass": ok, "trunk_sha_unchanged": before == after, "trunk_params_in_optimizers": n_trunk_in_opt, "trunk_grad_abs": tg, "zg_all_nonzero": zg["all_nonzero"], "zg_bad": zg["zero_or_missing"],
            "arm": regress}


def ctrl_red(n: int, seed: int = C.RED_SEED, regress=None) -> dict:
    Y = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
    Yr, perm, nfix = T.red_labels(Y, seed, regress)
    return {"pass": bool(nfix == 0 and sorted(perm.tolist()) == list(range(n))), "n": n, "n_fixed_points": nfix, "arm": regress}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pass", help="CTRL-PASS on the REAL C1 and the first 16 sorted pool tokens (frames decoded live)")
    for f in ("--index", "--ckpt", "--ckpt-sha256", "--calib-table", "--calib", "--device", "--out"):
        p.add_argument(f, required=True)
    p.add_argument("--deterministic", required=True, choices=("on", "off"), help="AMENDMENT 3: on = torch.use_deterministic_algorithms(True); needs CUBLAS_WORKSPACE_CONFIG=:4096:8 set before CUDA initialises")
    p.add_argument("--fixture", required=True, choices=("first", "spread"), help="AMENDMENT 3: first = the first 16 sorted pool rows (all fold 0); spread = l2_common.spread_rows (every fold)")
    a = ap.parse_args(argv)
    import torch
    if a.deterministic == "on":
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            raise SystemExit("REFUSED: --deterministic on needs CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment before CUDA initialises")
        torch.use_deterministic_algorithms(True)
    pool = C.Pool(a.index, verify_sha=True, limit=(16 if a.fixture == "first" else None))
    rows = np.arange(16) if a.fixture == "first" else C.spread_rows(pool, 16)
    model, _ = C.load_c1(a.ckpt, a.ckpt_sha256, a.device)
    get_inputs = T.make_get_inputs(pool, (model.cfg.img_h, model.cfg.img_w), (C.CalibTable(a.calib_table) if a.calib == "table" else None), a.calib, 4)
    img, cal = get_inputs(rows)
    Y = pool.label_array()[rows]
    arms = ("s0", "red")
    Yarm = {x: T.red_labels(Y, C.RED_SEED)[0] if C.ARMS[x]["red"] else Y for x in arms}
    tr = T.L2Trainer(model, arms, lr=5e-5, warmup=50, weight_decay=0.01, gamma=2.0, device=a.device)
    plan = T.batch_plan(16, 8, 2, 0)
    fx_props, fx_fold = np.ascontiguousarray(pool.props[rows]), np.ascontiguousarray(pool.fold[rows])
    props_t, fold_t = torch.from_numpy(fx_props), torch.from_numpy(fx_fold)
    for u in range(2):
        idx = torch.from_numpy(plan[u])
        T.shared_step(model, tr, u, img[idx], None if cal is None else cal[idx], props_t[idx], {k: torch.from_numpy(v)[idx] for k, v in Yarm.items()}, fold_t[idx], device=a.device)
    mism = []
    for k in tr.keys:
        arm, m = k.split("/")
        ref = T.reference_single_run(model, arm, "full" if m == "full" else int(m[1:]), steps=2, plan=plan, get_inputs=lambda idx: (img[torch.from_numpy(idx)], None if cal is None else cal[torch.from_numpy(idx)]),
                                     Y_arm=Yarm[arm], tok_fold_all=fx_fold, pool_props=fx_props, lr=5e-5, warmup=50, weight_decay=0.01, gamma=2.0, device=a.device)
        got = tr.scorers[k].state_dict()
        if not all(torch.equal(got[n], ref[n]) for n in ref):
            mism.append(k)
    res = {"pass": not mism, "n_models": len(tr.keys), "mismatched_models": mism, "evidence": "MEASURED (real C1, 16 tokens, 2 steps)",
           "deterministic": a.deterministic, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
           "fixture": a.fixture, "rows": [int(r) for r in rows], "folds": [int(f) for f in fx_fold], "n_updates": {k: int(tr.n_updates[k]) for k in tr.keys}}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("ZZL2_CTRL_PASS", json.dumps(res))
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
