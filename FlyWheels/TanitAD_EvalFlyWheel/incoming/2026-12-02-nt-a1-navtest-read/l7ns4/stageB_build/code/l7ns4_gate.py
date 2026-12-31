#!/usr/bin/env python3
"""l7ns4_gate -- the L7-NS-4 launch-gate RUNNER and gate module (MM decision 4b): a separate module that IMPORTS ``stack/scripts/launch_gate.py``'s machinery
(HMAC token, argv sha256, data fingerprints, the key) and adds NEW profile dicts.  ``launch_gate.py`` is NOT edited, so no existing profile fingerprint moves.

    python l7ns4_gate.py run    --profile l7ns4-a-s0 --argv-file ARGV.json --commit <40-hex> --out-dir DIR [--key-file F]   # seven checks + their regression arms -> token
    python l7ns4_gate.py verify --token T.json --argv-file ARGV.json [--key-file F]                                      # MATCH / REFUSED
    python l7ns4_gate.py exec   --token T.json --argv-file ARGV.json                                                     # verify, then run the trainer on the bound argv

Checks (BUILD_PLAN sec. 4): G-HYG, G-DVB, G-LIVE, G-CLOCK, G-EVAL, G-CKPT, G-SUITE.  Each has a DELIBERATE-REGRESSION arm that must make it FAIL; if a regression arm does not
fail, the check itself is broken and the gate FAILS.  The token has launch_gate's schema ("tanitad.launch_gate/1", kind "launch-gate-token"), HMAC-signed with the host key.
Binding: profile, commit, tree_sha256 (sha256 over this package's code/*.py, NOT launch_gate's stack/ + taniteval/ tree), argv sha256 (+ the argv), data manifest.

launch_gate is found through ``L7NS4_LAUNCH_GATE_DIR`` (default: the L7-NS-2 snapshot of the tree).  UNVERIFIED against the current tip's launch_gate.py (the snapshot is 6,793
lines; the tip's is longer): ``_require_machinery`` fails loud if a name used here is missing, and the MM must run ``l7ns4_gate.py selftest`` against the tip tree before minting.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l7ns4_head as H  # noqa: E402

CHECKS = ("G-HYG", "G-DVB", "G-LIVE", "G-CLOCK", "G-EVAL", "G-CKPT", "G-SUITE")
SMOKE_TOKENS = 20
NEEDED = ("argv_sha256", "canonical_json", "sign", "signature_ok", "load_key", "key_id", "data_manifest", "data_manifest_problems", "fp_key", "write_json", "read_json",
          "utc_now", "sha256_file", "sha256_bytes", "scrub", "flag_pairs", "load_argv_file", "GateError", "GATE_SCHEMA", "_host")
RECIPE = {"k-pick": "16", "k-train": "32", "m-grid": "0,0.02,0.05", "w-nc": "1", "w-dac": "1", "w-ttc": "1", "w-c": "1", "w-ep": "1", "w-ddc": "1", "gamma": "2",
          "lr": "1e-3", "wd": "0.01", "batch-tokens": "32", "epochs": "40", "saved-epochs": "0,5,10,20,40", "hidden1": "512", "hidden2": "256", "dropout": "0.1",
          "rank-key": "sel_score_v3"}


def profiles() -> dict:
    """NEW profile dicts (never merged into launch_gate.PROFILES on disk).  ``expect`` = the sealed recipe literals (card sec. 6.1) + the arm / seed."""
    out = {}
    for name, arm, seed in (("l7ns4-a-s0", "a-sub", 0), ("l7ns4-a-s1", "a-sub", 1), ("l7ns4-a-red", "a-red", 0), ("l7ns4-a-pdms-s0", "a-pdms", 0), ("l7ns4-a-pdms-s1", "a-pdms", 1)):
        out[name] = {"runner": "l7ns4", "trainer": "l7ns4_train_a.py", "arm": arm, "seed": seed, "expect": dict(RECIPE, arm=arm, seed=str(seed)),
                     "output_flags": ("--out",), "meta_required_flags": (), "required_checks": CHECKS}
    return out


def _L():
    # MM 2026-12-04: NO default. The old default silently imported the L7-NS-2 snapshot (6,793 lines; the tip's launch_gate.py
    # has 12,526), so a mint could run against a stale gate. Tests name their snapshot explicitly (tests/conftest.py); a mint
    # points this at an export of the landing commit's stack/scripts and runs `selftest` there first.
    d = os.environ.get("L7NS4_LAUNCH_GATE_DIR")
    if not d:
        raise RuntimeError("L7NS4_LAUNCH_GATE_DIR is not set: name the launch_gate.py directory of the commit you mint at "
                           "(an export of <commit>:stack/scripts); there is deliberately no default")
    for p in (d, os.path.dirname(d)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import launch_gate as L  # noqa: WPS433
    miss = [n for n in NEEDED if not hasattr(L, n)]
    if miss:
        raise RuntimeError(f"launch_gate at {d} lacks {miss}: the import route is infeasible against this tree (fallback = a launch_gate patch, MM decision 4b)")
    return L


def code_tree_manifest() -> dict:
    L = _L()
    return {f: L.sha256_file(os.path.join(HERE, f)) for f in sorted(os.listdir(HERE)) if f.endswith(".py")}


def code_tree_digest() -> str:
    m = code_tree_manifest()
    return hashlib.sha256("".join(f"{p}\t{h}\n" for p, h in sorted(m.items())).encode()).hexdigest()


# --------------------------------------------------------------------------------------------------------------------- argv rules
def parse_argv(argv: list):
    import l7ns4_train_a as TA
    try:
        return TA.parser().parse_args(argv)
    except SystemExit:
        return None


def argv_reasons(prof: dict, argv: list) -> list:
    """Every lever NAMED in the argv (C-REACH iv: no enabling default exists), every value == the sealed recipe literal, no stray / smoke / token flag."""
    import l7ns4_train_a as TA
    L = _L()
    r = []
    pairs = L.flag_pairs(argv)
    flags = {f: v for f, v in pairs}
    for lev in TA.LEVERS + TA.PATHS:
        if "--" + lev not in flags:
            r.append(f"lever --{lev} is not named in the argv")
    for f in flags:
        if f.lstrip("-") not in TA.LEVERS + TA.PATHS:
            r.append(f"flag {f} is not a declared Stage A flag (--token and --max-tokens are never part of a gated argv)")
    for lev, want in prof["expect"].items():
        got = (flags.get("--" + lev) or [None])[0]
        if got is not None and got != want:
            r.append(f"--{lev} {got} != the sealed recipe {want}")
    return r


# --------------------------------------------------------------------------------------------------------------------- checks
def _fail(ev, why):
    ev["status"] = "FAIL"
    ev.setdefault("reasons", []).append(why)
    return ev


def check_hyg(cfg_dict: dict, *, lax: bool = False) -> dict:
    """The config dataclass refuses an undeclared attribute / key, a missing lever, and an attribute add on an instance."""
    ev = {"check": "G-HYG", "status": "PASS", "reasons": []}
    cls = H.HeadCfg
    from_dict = cls.from_dict
    if lax:                                                          # the deliberate regression: a permissive from_dict
        def from_dict(d):                                            # noqa: F811
            names = {f.name for f in dataclasses.fields(cls)}
            return cls(**{k: v for k, v in dict(d, m_grid=tuple(d["m_grid"]), saved_epochs=tuple(d["saved_epochs"])).items() if k in names})
    cfg = cls.from_dict(cfg_dict) if not lax else from_dict(cfg_dict)
    for probe, expect_raise in (({**cfg_dict, "bogus": 1}, True), ({k: v for k, v in cfg_dict.items() if k != "lr"}, True)):
        try:
            from_dict(probe)
            raised = False
        except (ValueError, TypeError):
            raised = True
        if raised != expect_raise:
            _fail(ev, f"from_dict accepted {sorted(set(probe) ^ set(cfg_dict))}")
    try:
        setattr(cfg, "bogus", 1)
        _fail(ev, "an undeclared attribute could be set on a HeadCfg instance")
    except (AttributeError, TypeError, dataclasses.FrozenInstanceError):
        pass
    return ev


def check_dvb(ns, cfg: H.HeadCfg, prof: dict, expect_override: dict | None = None) -> dict:
    """Every argv lever == the value of the object BUILT from it (model dims, dropout, optimiser, loss weights, schedule) == the sealed recipe literal."""
    ev = {"check": "G-DVB", "status": "PASS", "reasons": [], "built": {}}
    exp = dict(prof["expect"], **(expect_override or {}))
    model = H.Head(cfg, np.zeros(H.N_FEATURES, np.float32), np.ones(H.N_FEATURES, np.float32))
    opt = H.make_optimizer(cfg, model)
    built = {"hidden1": model.net[1].out_features, "hidden2": model.net[4].out_features, "dropout": model.net[3].p, "n_out": model.last.out_features,
             "lr": opt.param_groups[0]["lr"], "wd": opt.param_groups[0]["weight_decay"], "betas": list(opt.param_groups[0]["betas"]),
             "k_pick": cfg.k_pick, "k_train": cfg.k_train, "m_grid": list(cfg.m_grid), "batch_tokens": cfg.batch_tokens, "epochs": cfg.epochs,
             "saved_epochs": list(cfg.saved_epochs), "gamma": cfg.gamma, "rank_key": cfg.rank_key, "arm": cfg.arm, "seed": cfg.seed}
    ev["built"] = built
    want = {"hidden1": int(exp["hidden1"]), "hidden2": int(exp["hidden2"]), "dropout": float(exp["dropout"]), "n_out": 1 if exp["arm"] == "a-pdms" else 6, "lr": float(exp["lr"]),
            "wd": float(exp["wd"]), "betas": [0.9, 0.999], "k_pick": int(exp["k-pick"]), "k_train": int(exp["k-train"]), "m_grid": [float(x) for x in exp["m-grid"].split(",")],
            "batch_tokens": int(exp["batch-tokens"]), "epochs": int(exp["epochs"]), "saved_epochs": [int(x) for x in exp["saved-epochs"].split(",")],
            "gamma": float(exp["gamma"]), "rank_key": exp["rank-key"], "arm": exp["arm"], "seed": int(exp["seed"])}
    for k, v in want.items():
        if built[k] != v:
            _fail(ev, f"built {k} = {built[k]} != declared {v}")
    # loss weights: the built loss must use the argv weights (probe: total == sum w_t * per_t with the SAME logits)
    g = torch.Generator().manual_seed(0)
    logits, Y = torch.randn(4, 3, cfg.n_out, generator=g), torch.rand(4, 3, 7, generator=g)
    total, per = H.head_loss(cfg, logits, Y, torch.ones(4, 3))
    if cfg.arm != "a-pdms":
        w = {t: float(exp[f"w-{t}"]) for t in H.TERMS}
        ref = sum(w[t] * per[t] for t in H.TERMS)
        if abs(float(total) - float(ref)) > 1e-6:
            _fail(ev, f"built loss {float(total):.6f} != sum of the declared weights x terms {float(ref):.6f}")
    # schedule: the fit loop takes batch_tokens / epochs from cfg
    steps = []
    X, Yd = np.random.default_rng(0).normal(size=(10, 4, H.N_FEATURES)).astype(np.float32), np.random.default_rng(1).random((10, 4, 7)).astype(np.float32)
    cfg2 = dataclasses.replace(cfg, epochs=2, saved_epochs=(0, 2), batch_tokens=4)
    saved = H.fit_head(cfg2, X, Yd, np.ones((10, 4), bool), 0, hooks={"after_backward": lambda m, p, s: steps.append(s)})
    if len(steps) != 2 * 3 or sorted(saved) != [0, 2]:
        _fail(ev, f"the fit loop ran {len(steps)} steps / saved {sorted(saved)} for epochs 2, batch 4, 10 tokens (expected 6 / [0, 2])")
    return ev


def live_probe(cfg: H.HeadCfg, X, Y, valid, loss_fn=None) -> dict:
    """One real-data (or fixture) smoke: per-term losses finite and > 0, every parameter group a finite NON-ZERO gradient, every output row's gradient non-zero, and the ZERO controls
    (features are non-grad leaves, the DDC logit's gradient through the PICK path is EXACTLY 0.0, the z-score buffers are not parameters)."""
    ev = {"check": "G-LIVE", "status": "PASS", "reasons": []}
    rec = {"terms": None, "grad": {}, "row_grad": None}

    def after(model, per, step):
        if step == 0:
            rec["terms"] = {k: float(v.detach()) for k, v in per.items()}
            rec["grad"] = {n: (float(p.grad.abs().sum()) if p.grad is not None else None) for n, p in model.named_parameters()}
            rec["row_grad"] = [float(x) for x in model.last.weight.grad.abs().sum(1)]
            rec["finite"] = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())

    t0 = time.time()
    c1 = dataclasses.replace(cfg, epochs=1, saved_epochs=(0, 1), batch_tokens=max(1, min(cfg.batch_tokens, len(X) // 2 or 1)))
    saved = H.fit_head(c1, X, Y, valid, 0, hooks={"after_backward": after}, loss_fn=loss_fn)
    ev["s_per_epoch"] = round(time.time() - t0, 3)
    ev["terms"], ev["row_grad"] = rec["terms"], rec["row_grad"]
    if rec["terms"] is None:
        return _fail(ev, "the backward hook never fired")
    for t, v in rec["terms"].items():
        if not (np.isfinite(v) and v > 0):
            _fail(ev, f"loss term {t} = {v}")
    if cfg.arm != "a-pdms" and set(rec["terms"]) != set(H.TERMS):
        _fail(ev, f"the loss carries terms {sorted(rec['terms'])}, declared {list(H.TERMS)}")
    for n, v in rec["grad"].items():
        if v is None or not np.isfinite(v) or v == 0.0:
            _fail(ev, f"parameter group {n}: gradient {v}")
    if not rec["finite"]:
        _fail(ev, "a non-finite gradient")
    for j, v in enumerate(rec["row_grad"]):
        if not v > 0.0:
            _fail(ev, f"output row {j} ({(H.TERMS if cfg.arm != 'a-pdms' else ('pdms',))[j]}) has gradient {v}: its loss term never reaches the head")
    # zero controls
    model = H.build_model(cfg, saved[1]).train()
    xt = torch.as_tensor(X[:4], dtype=torch.float32)
    if xt.requires_grad:
        _fail(ev, "features require grad")
    logits = model(xt)
    logits.retain_grad()
    if cfg.arm != "a-pdms":
        S = H.expected_pdms(torch.sigmoid(logits)[..., :5])
        S.sum().backward()
        ddc = float(logits.grad[..., 5].abs().sum())
        ev["ddc_pick_grad"] = ddc
        if ddc != 0.0:
            _fail(ev, f"the DDC logit receives gradient {ddc} through the pick path (must read EXACTLY 0.0)")
        if not float(logits.grad[..., :5].abs().sum()) > 0.0:
            _fail(ev, "the five pick terms receive no gradient through the pick path")
    if xt.grad is not None:
        _fail(ev, "features received a gradient")
    if {n for n, _ in model.named_parameters()} & {"mu", "sd"}:
        _fail(ev, "the z-score statistics are trainable parameters")
    return ev


def loss_without_dac(cfg, logits, Y, valid):
    """The deliberate regression of T-REACH-A: the DAC loss line deleted."""
    den = valid.sum().clamp_min(1.0)
    per, loss = {}, logits.sum() * 0.0
    for j, t in enumerate(H.TERMS):
        e = H.qfl(logits[..., j], Y[..., j], cfg.gamma)
        per[t] = (e * valid).sum() / den
        if t != "dac":
            loss = loss + cfg.weights()[t] * per[t]
    return loss, per


def clock_check(tokens_fan: list, tokens_q: list, tokens_lab: list, seeds: np.ndarray, ref_seeds: np.ndarray | None, traj: np.ndarray, ep: np.ndarray, shifted: bool = False) -> dict:
    """G-CLOCK (exact form, MM 2026-12-04): features and labels are the SAME token at the SAME inference seed.
    ``tokens_lab`` = the token STORED INSIDE each label file, read in the order the label matrix is built; it must equal the fan's and q's token order.
    The regression arm shifts the label index by one token and must FAIL on that comparison.
    The within-token Spearman of path length vs EP is REPORTED, never judged: on the real bank it does not separate aligned from shifted labels
    (100 tokens: 0.158 vs 0.133, MEASURED at the first real mint at c0bb2698), because candidate k follows a similar template in every scene.
    The earlier form judged that statistic (margin >= 0.08); it passed only on the synthetic test fixture, where EP was built from path length."""
    ev = {"check": "G-CLOCK", "status": "PASS", "reasons": []}
    tl = [str(t) for t in tokens_lab]
    if shifted:
        tl = tl[-1:] + tl[:-1]
        ep = np.roll(ep, 1, axis=0)
    tf = [str(t) for t in tokens_fan]
    if tf != [str(t) for t in tokens_q]:
        _fail(ev, "fan / q token order differs")
    if tf != tl:
        bad = sum(a != b for a, b in zip(tf, tl)) + abs(len(tf) - len(tl))
        _fail(ev, f"the label files' stored tokens differ from the fan's token order on {bad} of {len(tf)} tokens")
    ev["n_tokens_checked"] = len(tf)
    if ref_seeds is not None and not np.array_equal(seeds, ref_seeds):
        _fail(ev, "the fan's per-token inference seeds differ from the banked s0 seeds")
    seg =np.linalg.norm(np.diff(np.concatenate([np.zeros_like(traj[:, :, :1]), traj], 2), axis=2), axis=-1).sum(-1)

    def sp(a, b):
        out = []
        for x, y in zip(a, b):
            if np.ptp(x) == 0 or np.ptp(y) == 0:
                continue
            rx, ry = np.argsort(np.argsort(x)) - (len(x) - 1) / 2, np.argsort(np.argsort(y)) - (len(y) - 1) / 2
            out.append(float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum())))
        return float(np.mean(out))

    al, sh = sp(seg, ep), sp(seg, np.roll(ep, 1, axis=0))
    ev["spearman_aligned_diagnostic"], ev["spearman_one_token_shift_diagnostic"] = al, sh
    return ev


def eval_check(cfg: H.HeadCfg, X, Y, valid, own_pos, perturb: bool = False) -> dict:
    """G-EVAL: the READER's loader (torch.load of the checkpoint file -> H.build_model -> l7ns4_read.ho_cell) reproduces the trainer's own predictions BIT-EXACT."""
    import l7ns4_read as R
    ev = {"check": "G-EVAL", "status": "PASS", "reasons": []}
    c1 = dataclasses.replace(cfg, epochs=1, saved_epochs=(1,), batch_tokens=max(1, len(X) // 2))
    saved = H.fit_head(c1, X, Y, valid, 0)
    trainer_S = H.scores_from_probs(c1, H.predict_probs(H.build_model(c1, saved[1]), X))
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "ckpt.pt")
        torch.save(saved[1], p)
        st = torch.load(p)
    if perturb:
        k = next(k for k in st if st[k].dtype.is_floating_point and k.startswith("net"))
        st[k] = st[k] + 1e-3
    pos_trainer = H.pick_positions(trainer_S[:, :c1.k_pick], valid[:, :c1.k_pick], 0.0, own_pos)

    class _Ci:                                                         # ho_cell's bootstrap is not under test here
        AGG_SINGLE_STAGE = "x"

        @staticmethod
        def log_cluster_bootstrap(x, clusters, **k):
            return {"status": "OK", "point": float(np.mean(x)), "lo": 0.0, "hi": 0.0, "n_clusters": len(set(clusters))}

    cell = R.ho_cell(c1, {1: st}, (1, 0.0), X, valid, Y[:, :c1.k_pick], own_pos, [str(i) for i in range(len(X))], _Ci)
    reader_S = H.scores_from_probs(c1, H.predict_probs(H.build_model(c1, st), X))
    ev["S_bit_exact"] = bool(np.array_equal(trainer_S, reader_S))
    ev["picks_equal"] = bool(np.array_equal(pos_trainer, cell["pos"]))
    if not (ev["S_bit_exact"] and ev["picks_equal"]):
        _fail(ev, "the reader's rebuilt head does not reproduce the trainer's predictions bit-exact")
    return ev


def ckpt_check(cfg: H.HeadCfg, X, Y, valid, perturb: bool = False) -> dict:
    """G-CKPT: save -> load is bit-exact for every saved epoch (the payload is the state_dict only: no wall-clock field enters the compared bytes)."""
    ev = {"check": "G-CKPT", "status": "PASS", "reasons": []}
    c1 = dataclasses.replace(cfg, epochs=2, saved_epochs=(0, 1, 2), batch_tokens=max(1, len(X) // 2))
    saved = H.fit_head(c1, X, Y, valid, 0)
    with tempfile.TemporaryDirectory() as td:
        for e, st in saved.items():
            p = os.path.join(td, f"e{e}.pt")
            torch.save(st, p)
            back = torch.load(p)
            if perturb:
                k = next(iter(back))
                back[k] = back[k] + 1e-6 if back[k].dtype.is_floating_point else back[k]
            for k in st:
                if st[k].numpy().tobytes() != back[k].numpy().tobytes():
                    _fail(ev, f"epoch {e}: {k} differs after a save/load round trip")
                    return ev
    return ev


def suite_check(tests_dir: str, py: str, *, inject_failure: bool = False) -> dict:
    """G-SUITE: every test FILE (never -k) passes with 0 failures.  The gate's own test file is excluded (it calls the gate: recursion) by L7NS4_IN_SUITE."""
    ev = {"check": "G-SUITE", "status": "PASS", "reasons": [], "files": {}}
    env = dict(os.environ, L7NS4_IN_SUITE="1", CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    files = sorted(f for f in os.listdir(tests_dir) if f.startswith("test_") and f.endswith(".py"))
    if inject_failure:
        td = tempfile.mkdtemp(prefix="l7ns4_canary_")
        open(os.path.join(td, "test_canary.py"), "w").write("def test_red():\n    assert False\n")
        tests_dir, files = td, ["test_canary.py"]
    for f in files:
        r = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(tests_dir, f)], capture_output=True, text=True, env=env)
        ev["files"][f] = {"rc": r.returncode, "tail": r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]}
        if r.returncode != 0:
            _fail(ev, f"{f}: rc {r.returncode}: {ev['files'][f]['tail']}")
    if not files:
        _fail(ev, "no test files")
    return ev


# --------------------------------------------------------------------------------------------------------------------- orchestration
def run_checks(prof: dict, argv: list, tests_dir: str, py: str, data: dict | None = None) -> dict:
    """-> {check: evidence} plus {check+'/regression': evidence} for every deliberate-regression arm.  ``data`` = fixture dict {X, Y, valid, own_pos, clock: {...}} or None (real bank)."""
    import l7ns4_train_a as TA
    ns = parse_argv(argv)
    out = {}
    if ns is None:
        return {"ARGV": {"check": "ARGV", "status": "FAIL", "reasons": ["the argv does not parse with the Stage A trainer's parser (a lever is missing)"]}}
    cfg = TA.cfg_from_args(ns)
    cfg_dict = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
    out["ARGV"] = {"check": "ARGV", "status": "PASS" if not argv_reasons(prof, argv) else "FAIL", "reasons": argv_reasons(prof, argv)}
    out["G-HYG"] = check_hyg(cfg_dict)
    out["G-HYG/regression"] = check_hyg(cfg_dict, lax=True)
    out["G-DVB"] = check_dvb(ns, cfg, prof)
    out["G-DVB/regression"] = check_dvb(ns, cfg, prof, {"lr": "5e-2"})
    if data is None:
        a2 = argparse.Namespace(**vars(ns))
        P = TA.prepare(a2, cfg, SMOKE_TOKENS)
        B = P["B"]
        n = min(100, len(B["tokens"]))
        ref = os.environ.get("L7NS4_BANKED_FAN", "C:/Users/Admin/l7ns2_work/fans/bank/fan_R8_LEGAL.npz")
        ref_seeds = np.load(ref)["seed"][:n] if os.path.exists(ref) else None
        data = {"X": P["X"], "Y": P["Ytr"], "valid": P["valid"], "own_pos": P["own_pos"],
                # tokens_lab: the token stored INSIDE each label file (the earlier form passed the fan's own list here, so the comparison was vacuous).
                "clock": dict(tokens_fan=list(B["side"]["tokens"][:n]), tokens_q=list(B["side"]["qtok"][:n]),
                              tokens_lab=[str(np.load(os.path.join(ns.bank_scores, f"{t}.npz"), allow_pickle=False)["token"]) for t in B["side"]["tokens"][:n]],
                              seeds=np.asarray(B["fan"]["seed"])[:n], ref_seeds=ref_seeds, traj=np.asarray(B["fan"]["anchor_traj"])[:n], ep=B["L"][:n, :, 4])}
    X, Y, valid, own = data["X"], data["Y"], data["valid"], data["own_pos"]
    out["G-LIVE"] = live_probe(cfg, X, Y, valid)
    out["G-LIVE/regression"] = live_probe(cfg, X, Y, valid, loss_fn=loss_without_dac) if cfg.arm != "a-pdms" else {"status": "FAIL", "reasons": ["n/a: single-output arm (regression = A-SUB's)"]}
    out["G-CLOCK"] = clock_check(**data["clock"])
    out["G-CLOCK/regression"] = clock_check(**dict(data["clock"], shifted=True))
    out["G-EVAL"] = eval_check(cfg, X, Y, valid, own)
    out["G-EVAL/regression"] = eval_check(cfg, X, Y, valid, own, perturb=True)
    out["G-CKPT"] = ckpt_check(cfg, X, Y, valid)
    out["G-CKPT/regression"] = ckpt_check(cfg, X, Y, valid, perturb=True)
    out["G-SUITE"] = suite_check(tests_dir, py)
    out["G-SUITE/regression"] = suite_check(tests_dir, py, inject_failure=True)
    return out


def judge(ev: dict) -> tuple:
    """(verdict, reasons): PASS iff every check PASSes and every regression arm FAILs (a regression arm that passes means the check cannot detect its defect)."""
    reasons = []
    for k, v in ev.items():
        if "/regression" in k:
            if v["status"] != "FAIL":
                reasons.append(f"{k}: the deliberate-regression arm did NOT fail: the check is blind to its defect")
        elif v["status"] != "PASS":
            reasons.append(f"{k} {v['status']}: " + " | ".join(v.get("reasons", [])[:3]))
    return ("PASS" if not reasons else "FAIL"), reasons


def mint(profile: str, argv: list, commit: str, out_dir: str, key_file: str | None, tests_dir: str, py: str, data: dict | None = None) -> tuple:
    L = _L()
    prof = profiles()[profile]
    evs = run_checks(prof, argv, tests_dir, py, data)
    verdict, reasons = judge(evs)
    gin = {}
    man = L.data_manifest(argv, prof, [], gin)
    reasons += L.data_manifest_problems(man)
    if reasons:
        verdict = "FAIL"
    key = L.load_key(key_file, create=True)
    binding = {"profile": profile, "commit": commit, "tree_sha256": code_tree_digest(), "argv_sha256": L.argv_sha256(argv), "argv": list(argv), "trainer": prof["trainer"],
               "gate_inputs": gin, "data": man, "data_sha256": L.sha256_bytes(L.canonical_json(man)), "runner": "l7ns4"}
    token = {"schema": L.GATE_SCHEMA, "kind": "launch-gate-token", "verdict": verdict, "binding": binding,
             "checks": L.scrub({k: {"status": v["status"], "reasons": v.get("reasons", [])[:6]} for k, v in evs.items()}), "reasons": L.scrub(reasons),
             "gate_sha256": L.sha256_file(os.path.join(HERE, "l7ns4_gate.py")), "host": L._host(), "created_utc": L.utc_now(), "key_id": L.key_id(key)}
    token["hmac_sha256"] = L.sign(token, key)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{verdict}_{profile}_{commit[:12]}.json")
    L.write_json(path, token)
    L.write_json(os.path.join(out_dir, f"evidence_{profile}.json"), {k: {kk: vv for kk, vv in v.items()} for k, v in evs.items()})
    return verdict, path, reasons


def verify(token_path: str, argv: list, key_file: str | None = None) -> tuple:
    """Every field the token binds is RE-MEASURED here: signature, verdict, profile, argv, code tree, data fingerprints."""
    L = _L()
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
    prof = profiles().get(str(b.get("profile")))
    if prof is None or b.get("runner") != "l7ns4":
        reasons.append(f"profile {b.get('profile')!r} is not an l7ns4 profile")
        return False, reasons, {}
    if b.get("argv_sha256") != L.argv_sha256(argv) or b.get("argv") != argv:
        reasons.append("argv differs from the gated argv")
    if b.get("tree_sha256") != code_tree_digest():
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
        _L()
        print("ZZL7NS4GATE-IMPORT-OK")
        return 0
    L = _L()
    av = L.load_argv_file(a.argv_file)
    if a.cmd == "run":
        v, path, reasons = mint(a.profile, av, a.commit, a.out_dir, a.key_file, a.tests_dir, a.py)
        for r in reasons:
            print("REASON:", r)
        print(f"ZZL7NS4GATE-{v}ZZ {path}")
        return 0 if v == "PASS" else 1
    ok, reasons, info = verify(a.token, av, a.key_file)
    for r in reasons:
        print("REFUSED:", r)
    print("ZZL7NS4GATE-" + ("MATCH" if ok else "REFUSED") + "ZZ")
    if a.cmd == "verify" or not ok:
        return 0 if ok else 5
    tr = os.path.join(HERE, "l7ns4_train_a.py")
    return subprocess.call([a.py, tr] + av + ["--token", a.token])


if __name__ == "__main__":
    sys.exit(main())
