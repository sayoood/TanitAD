#!/usr/bin/env python3
"""l7ns4b_train -- L7-NS-4 Stage B trainer (PREREG_L7NS4_TRAINHEAD.md sec. 6.2, 7).  NOT to be run before the Stage B amendment is sealed and a gate token exists.

    python l7ns4b_train.py --arms b-sub,b-red --seed 0 --k-pick 16 --k-train 32 --m-grid 0,0.02,0.05 --w-nc 1 --w-dac 1 --w-ttc 1 --w-c 1 --w-ep 1 --w-ddc 1 --gamma 2 \
        --lr-dec 2e-5 --lr-head 1e-3 --wd 0.01 --warmup 200 --batch-tokens 8 --epochs 3 --saved-steps 0,625,1250,2500,5000,7500 --cand-dropout 0.5 --hidden1 512 --hidden2 256 \
        --head-dropout 0.1 --rank-key sel_score_v3 --dec-heads 8 --n-folds 5 --bank-fan F --bank-q Q --bank-scores DIR --bank-tokens T.json --navsim-ci C.py --cache-dir DIR \
        --a1-ckpt ckpt_ema_12478.pt --out DIR [--token PASS_TOKEN.json]

Every lever is REQUIRED (no enabling default exists).  ONE pass over the cache serves every fold model and the full-bank model of EVERY arm in the run (REFe CTRL-PASS pattern,
control C-PASS): per stream step, each model steps on the batch tokens OUTSIDE its own held-out fold (the full-bank model on all of them).  B-RED shares B-s0's run: same cache
stream, same dropout masks, permuted labels.  B-ID and B-UNTR are read-time arms of the B-s0 models (identity pick; step 0), they need no run.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l7ns4_data as D  # noqa: E402
import l7ns4_head as H  # noqa: E402
import l7ns4_stats as ST  # noqa: E402
import l7ns4b_cache as C  # noqa: E402
import l7ns4b_scoredec as SD  # noqa: E402

RED_SEED = 20261204
ARMS_B = ("b-sub", "b-red")
N_FAN = 23                                           # the 23 sealed fan features of Stage A's 407 columns
LEVERS = ("arms", "seed", "k-pick", "k-train", "m-grid", "w-nc", "w-dac", "w-ttc", "w-c", "w-ep", "w-ddc", "gamma", "lr-dec", "lr-head", "wd", "warmup", "batch-tokens", "epochs",
          "saved-steps", "cand-dropout", "hidden1", "hidden2", "head-dropout", "rank-key", "dec-heads", "n-folds")
PATHS = ("bank-fan", "bank-q", "bank-scores", "bank-tokens", "navsim-ci", "cache-dir", "a1-ckpt", "out")


@dataclass(frozen=True, slots=True)
class BCfg:
    """Every lever a declared field with NO default (G-HYG: ``from_dict`` refuses an unknown or a missing key)."""
    arms: tuple
    seed: int
    k_pick: int
    k_train: int
    m_grid: tuple
    w_nc: float
    w_dac: float
    w_ttc: float
    w_c: float
    w_ep: float
    w_ddc: float
    gamma: float
    lr_dec: float
    lr_head: float
    wd: float
    warmup: int
    batch_tokens: int
    epochs: int
    saved_steps: tuple
    cand_dropout: float
    hidden1: int
    hidden2: int
    head_dropout: float
    rank_key: str
    dec_heads: int
    n_folds: int

    @classmethod
    def from_dict(cls, d: dict) -> "BCfg":
        names = {f.name for f in dataclasses.fields(cls)}
        extra, missing = sorted(set(d) - names), sorted(names - set(d))
        if extra:
            raise ValueError(f"BCfg refuses undeclared attributes {extra} (G-HYG)")
        if missing:
            raise ValueError(f"BCfg: declared levers without a value {missing} (no enabling default exists)")
        d = dict(d)
        d["arms"] = tuple(str(a) for a in d["arms"])
        if not d["arms"] or any(a not in ARMS_B for a in d["arms"]):
            raise ValueError(f"arms {d['arms']} not within {ARMS_B}")
        d["m_grid"] = tuple(float(x) for x in d["m_grid"])
        d["saved_steps"] = tuple(int(x) for x in d["saved_steps"])
        return cls(**d)

    def head_cfg(self) -> H.HeadCfg:
        """The Stage A config object that carries the loss weights / gamma / pick rule (arm 'a-sub': five pick terms + the DDC auxiliary)."""
        return H.HeadCfg.from_dict(dict(arm="a-sub", seed=self.seed, k_pick=self.k_pick, k_train=self.k_train, m_grid=self.m_grid, w_nc=self.w_nc, w_dac=self.w_dac, w_ttc=self.w_ttc,
                                        w_c=self.w_c, w_ep=self.w_ep, w_ddc=self.w_ddc, gamma=self.gamma, lr=self.lr_head, wd=self.wd, batch_tokens=self.batch_tokens, epochs=1,
                                        saved_epochs=(0, 1), hidden1=self.hidden1, hidden2=self.hidden2, dropout=self.head_dropout, rank_key=self.rank_key))

    def total_steps(self, n_tokens: int) -> int:
        return self.epochs * int(np.ceil(n_tokens / self.batch_tokens))


# --------------------------------------------------------------------------------------------------------------------- model
class BHead(H.Head):
    """Stage A's head (``l7ns4_head.Head``, UNEDITED) with the input width taken from the statistics (407 on A1; the toy fixtures use fewer): same layers, same ``net`` indices."""

    def __init__(self, cfg: H.HeadCfg, mu: np.ndarray, sd: np.ndarray):
        nn.Module.__init__(self)
        self.register_buffer("mu", torch.as_tensor(np.asarray(mu, np.float32)))
        self.register_buffer("sd", torch.as_tensor(np.maximum(np.asarray(sd, np.float32), 1e-6)))
        n_in = len(mu)
        self.net = nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, cfg.hidden1), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden1, cfg.hidden2), nn.GELU(),
                                 nn.Linear(cfg.hidden2, cfg.n_out))


class BModel(nn.Module):
    """``score_dec`` (trainable copy) -> q_online -> [fan23 | q_online] in Stage A's column order -> the fresh per-term head (Stage A's shape, input width 407)."""

    def __init__(self, cfg: BCfg, score_dec: SD.ScoreDec, mu: np.ndarray, sd: np.ndarray, q_cols: slice):
        super().__init__()
        self.score_dec = score_dec
        self.head = BHead(cfg.head_cfg(), mu, sd)
        self.q_cols = q_cols
        self.detach_between = False                  # ONLY the deliberate-regression arm of C-REACH sets this (A1's own cascade cut)

    def features(self, X32: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        f = X32.clone()
        f[..., self.q_cols] = q
        return f

    def forward(self, scene: dict, sub: torch.Tensor | None = None) -> torch.Tensor:
        """``scene``: float tensors from ``CacheReader.get`` (B tokens).  ``sub`` unused (reserved).  -> logits [B, 32, 6]."""
        q = self.score_dec(scene["x32"], scene["kv"], scene["cond"], scene["agents"], scene["agent_pad"], scene["bev"], scene["phi32"], scene["t"].reshape(-1),
                          detach_between_layers=self.detach_between)
        return self.head(self.features(scene["X32"], q))

    def param_groups(self, cfg: BCfg) -> list:
        return [{"params": list(self.score_dec.parameters()), "lr": cfg.lr_dec}, {"params": list(self.head.parameters()), "lr": cfg.lr_head}]


def make_optimizer(cfg: BCfg, model: BModel) -> torch.optim.Optimizer:
    """The ONE place the optimiser is built (G-DVB reads lr per group / weight decay / betas back from the object this returns)."""
    return torch.optim.AdamW(model.param_groups(cfg), betas=(0.9, 0.999), weight_decay=cfg.wd)


def warm_scale(step: int, warmup: int) -> float:
    return min(1.0, (step + 1) / float(warmup)) if warmup > 0 else 1.0


def locate_q_cols(X32: np.ndarray, q_ref: np.ndarray) -> slice:
    """Which block of Stage A's 407 columns is A1's q (the rest = the 23 fan features): asserted by CONTENT, never by the column-name list."""
    nq = q_ref.shape[-1]
    for sl in (slice(X32.shape[-1] - nq, X32.shape[-1]), slice(0, nq)):
        if np.array_equal(np.asarray(X32[..., sl], np.float32), np.asarray(q_ref, np.float32)):
            return sl
    raise ValueError("neither column block of X32 equals A1's q: the feature layout is not 23 fan | 384 q (or q | fan)")


# --------------------------------------------------------------------------------------------------------------------- stream / dropout
def batch_stream(n_tokens: int, batch_tokens: int, epochs: int, seed: int) -> list:
    """The shared token order: per epoch a seeded permutation, cut into batches (the last may be short).  Deterministic given ``seed``."""
    gen = torch.Generator().manual_seed(int(seed))
    out = []
    for _ in range(epochs):
        perm = torch.randperm(n_tokens, generator=gen).numpy()
        out += [perm[a:a + batch_tokens] for a in range(0, n_tokens, batch_tokens)]
    return out


def cand_keep_mask(seed: int, step: int, n_rows: int, k: int, p_drop: float) -> torch.Tensor:
    """[n_rows, k] bool: candidate dropout (GTRS), drawn for the WHOLE stream batch (so a fold model's filtered sub-batch sees the same rows' masks as a separate run); at least
    one candidate per token survives (the best-ranked one is restored if all were dropped).  p_drop 0 -> all True."""
    g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(step))
    keep = torch.rand(n_rows, k, generator=g) >= float(p_drop)
    none = ~keep.any(1)
    keep[none, 0] = True
    return keep


def fold_member(fold: np.ndarray, m: int, n_folds: int, ix: np.ndarray) -> np.ndarray:
    """Positions within ``ix`` that model ``m`` trains on: m < n_folds = every token outside fold m; m == n_folds (the full-bank model) = all."""
    return np.arange(len(ix)) if m == n_folds else np.flatnonzero(fold[ix] != m)


# --------------------------------------------------------------------------------------------------------------------- training (the C-PASS pass)
def train_models(cfg: BCfg, reader, fold: np.ndarray, Ytr: dict, valid: np.ndarray, make_score_dec, X_all: np.ndarray, q_cols: slice, n_steps: int | None = None, *,
                 same_pass_regression: bool = False, loss_fn=None, hooks: dict | None = None, only_models: dict | None = None) -> dict:
    """Train every (arm, model) of the run in ONE pass.  -> {arm: {m: {step: state_dict(cpu)}}}.
    ``make_score_dec()`` returns a fresh copy of A1's pinned modules (each model its own storage).  ``Ytr[arm]`` [T, k_train, 7] labels (permuted for b-red).
    ``same_pass_regression``: the DELIBERATE REGRESSION of C-PASS -- a fold model also steps on its OWN held-out fold's tokens (-> the control must go RED).
    ``only_models`` {arm: [m,...]}: train only those models (the "N separate runs" side of C-PASS); the stream, masks and per-model seeds are identical."""
    T = len(valid)
    hcfg = cfg.head_cfg()
    stream = batch_stream(T, cfg.batch_tokens, cfg.epochs, cfg.seed)
    total = len(stream) if n_steps is None else min(len(stream), n_steps)
    saved = {a: {} for a in cfg.arms}
    models, opts = {}, {}
    fit_rows = {}
    for a in cfg.arms:
        for m in (only_models or {}).get(a, range(cfg.n_folds + 1)):
            tr = np.flatnonzero(fold != m) if m < cfg.n_folds else np.arange(T)
            rows = X_all[tr][valid[tr]]
            torch.manual_seed(cfg.seed * 10_007 + 97 * m + (13 if a == "b-red" else 0))
            md = BModel(cfg, make_score_dec(), rows.mean(0), rows.std(0), q_cols)
            models[(a, m)], opts[(a, m)] = md, make_optimizer(cfg, md)
            saved[a][m] = {}
            if 0 in cfg.saved_steps:
                saved[a][m][0] = _trainable_state(md)
    base_lr = {k: [g["lr"] for g in o.param_groups] for k, o in opts.items()}
    lf = loss_fn or H.head_loss
    for s in range(total):
        ix = stream[s]
        scene = reader.get(ix)
        keep_all = cand_keep_mask(cfg.seed, s, len(ix), cfg.k_train, cfg.cand_dropout)
        for (a, m), md in models.items():
            pos = fold_member(fold, m, cfg.n_folds, ix)
            if same_pass_regression and m < cfg.n_folds:
                pos = np.arange(len(ix))                                   # the regression: the fold model also updates on its own held-out fold
            if len(pos):
                sub = {k: v[pos] for k, v in scene.items()}
                tix = ix[pos]
                torch.manual_seed(cfg.seed * 7_919 + 31 * s + 97 * m + (13 if a == "b-red" else 0))
                md.train()
                logits = md(sub)
                v = torch.as_tensor(valid[tix], dtype=torch.float32) * keep_all[pos].float()
                loss, per = lf(hcfg, logits, torch.as_tensor(Ytr[a][tix], dtype=torch.float32), v)
                for g, lr in zip(opts[(a, m)].param_groups, base_lr[(a, m)]):
                    g["lr"] = lr * warm_scale(s, cfg.warmup)
                opts[(a, m)].zero_grad(set_to_none=True)
                loss.backward()
                if hooks and "after_backward" in hooks:
                    hooks["after_backward"](md, per, s, a, m)
                opts[(a, m)].step()
            if (s + 1) in cfg.saved_steps:
                saved[a][m][s + 1] = _trainable_state(md)
    return saved


def _trainable_state(md: BModel) -> dict:
    return {k: v.detach().clone().cpu() for k, v in md.state_dict().items()}


# --------------------------------------------------------------------------------------------------------------------- prediction / selection (cv5m)
@torch.no_grad()
def predict_scores(cfg: BCfg, state: dict, make_score_dec, mu_sd, q_cols: slice, reader, ix: np.ndarray, bs: int = 8) -> np.ndarray:
    """S [len(ix), k_train] float64: the fixed aggregator on the five pick terms."""
    md = BModel(cfg, make_score_dec(), *mu_sd, q_cols)
    md.load_state_dict(state)
    md.eval()
    out = []
    for a in range(0, len(ix), bs):
        out.append(torch.sigmoid(md(reader.get(ix[a:a + bs]))).numpy())
    return H.scores_from_probs(cfg.head_cfg(), np.concatenate(out)) if out else np.zeros((0, cfg.k_train))


@torch.no_grad()
def oof_all(cfg: BCfg, saved: dict, reader, fold: np.ndarray, valid: np.ndarray, X_all: np.ndarray, q_cols: slice, make_score_dec, bs: int = 8) -> dict:
    """Out-of-fold scores for EVERY (arm, saved step) in one read of the cache: token t is scored by the fold model that did not train on t's fold.  -> {arm: {step: S [T, k_train]}}.
    Same numbers as ``predict_scores`` per model (pinned by ``test_oof_all_equals_predict_scores``); one scene read serves all arms and steps (the IO is the cost, BUILD_PLAN sec. 3)."""
    hc = cfg.head_cfg()
    S = {a: {s: np.zeros(valid.shape, np.float64) for s in cfg.saved_steps} for a in cfg.arms}
    for k in range(cfg.n_folds):
        te, tr = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        rows = X_all[tr][valid[tr]]
        mds = {}
        for a in cfg.arms:
            for st in cfg.saved_steps:
                md = BModel(cfg, make_score_dec(), rows.mean(0), rows.std(0), q_cols)
                md.load_state_dict(saved[a][k][st])
                mds[(a, st)] = md.eval()
        for a0 in range(0, len(te), bs):
            ix = te[a0:a0 + bs]
            sc = reader.get(ix)
            for (a, st), md in mds.items():
                S[a][st][ix] = H.scores_from_probs(hc, torch.sigmoid(md(sc)).numpy())
    return S


def cv5m_select(cfg: BCfg, S_by_step: dict, valid: np.ndarray, Ytrue: np.ndarray, own_pos: np.ndarray, logs, ci) -> tuple:
    """Sec. 7 over the 5 folds, NOT nested: ``S_by_step[step]`` [T, k_train] OUT-OF-FOLD scores (token t scored by the model that did not train on its fold)."""
    steps = [s for s in cfg.saved_steps if s > 0]
    kp = cfg.k_pick
    return ST.select_cell({s: S_by_step[s][:, :kp] for s in steps}, valid[:, :kp], Ytrue[:, :kp], own_pos, logs, ci, cfg.m_grid, steps)


# --------------------------------------------------------------------------------------------------------------------- CLI
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in LEVERS + PATHS:
        ap.add_argument("--" + a, required=True)
    ap.add_argument("--token", default="", help="launch-gate PASS token (l7ns4b_gate refuses a trainer start without a matching one)")
    ap.add_argument("--max-tokens", default="0", help="smoke only (G-LIVE): first N tokens of the cache (0 = all)")
    return ap


def cfg_from_args(a) -> BCfg:
    return BCfg.from_dict(dict(
        arms=str(a.arms).split(","), seed=int(a.seed), k_pick=int(a.k_pick), k_train=int(a.k_train), m_grid=[float(x) for x in str(a.m_grid).split(",")], w_nc=float(a.w_nc),
        w_dac=float(a.w_dac), w_ttc=float(a.w_ttc), w_c=float(a.w_c), w_ep=float(a.w_ep), w_ddc=float(a.w_ddc), gamma=float(a.gamma), lr_dec=float(a.lr_dec), lr_head=float(a.lr_head),
        wd=float(a.wd), warmup=int(a.warmup), batch_tokens=int(a.batch_tokens), epochs=int(a.epochs), saved_steps=[int(x) for x in str(a.saved_steps).split(",")],
        cand_dropout=float(a.cand_dropout), hidden1=int(a.hidden1), hidden2=int(a.hidden2), head_dropout=float(a.head_dropout), rank_key=a.rank_key, dec_heads=int(a.dec_heads),
        n_folds=int(a.n_folds)))


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def enforce_token(argv: list, a) -> None:
    """A trainer started without a matching gate token refuses.  The smoke bypass needs BOTH the env var AND --max-tokens > 0, and a run record without a token is refused by the reader."""
    if os.environ.get("L7NS4_GATE_SMOKE") == "1" and int(a.max_tokens) > 0:
        return
    if not a.token:
        raise SystemExit("REFUSED: no launch-gate token (--token): the Stage B trainer starts only from l7ns4b_gate.py exec")
    import l7ns4b_gate as GB
    av = list(argv)
    i = av.index("--token")
    ok, reasons, _ = GB.verify_b(a.token, av[:i] + av[i + 2:])
    if not ok:
        raise SystemExit("REFUSED: gate token does not match this launch: " + "; ".join(reasons[:4]))


def prepare_b(a, cfg: BCfg, nmax: int = 0) -> dict:
    """Load the bank (Stage A's loader: fan, q, labels, survivors, top-K), the cache, and check cache == bank by token order and by CONTENT (idx32, x32).  Shared with the gate's smoke."""
    import l7ns4_train_a as TA
    hc = cfg.head_cfg()
    B = TA.load_bank(argparse.Namespace(bank_tokens=a.bank_tokens, bank_fan=a.bank_fan, bank_q=a.bank_q, bank_scores=a.bank_scores), hc)
    reader = C.CacheReader(a.cache_dir)
    sl = slice(0, nmax) if nmax else slice(None)
    toks = [str(t) for t in B["tokens"][sl]]
    if [str(t) for t in reader.tokens[sl]] != toks:
        raise SystemExit("REFUSED: the cache's token order differs from the bank's (cache built from another fan dump)")
    idx = B["idx"][sl][:, :cfg.k_train]
    fan_traj = np.asarray(B["fan"]["anchor_traj"])[sl]
    c0 = reader.get(np.arange(min(len(toks), 50)), ["idx32", "x32"])
    n0 = len(c0["idx32"])
    if not np.array_equal(c0["idx32"].numpy(), idx[:n0]) or not np.array_equal(c0["x32"].numpy(), D.gather(fan_traj[:n0], idx[:n0]).astype(np.float32)):
        raise SystemExit("REFUSED: cached idx32 / x32 differ from the bank's top-32 rows / emitted fan (the cache and the labels are not the same fan)")
    logs = list(B["logs"][sl])
    fold = D.fold_of_logs(B["log_names"], logs)
    D.assert_fold_disjoint(fold, logs)
    L = B["L"][sl]
    Ytrue = D.gather(L, idx)
    Ytr = {}
    for arm in cfg.arms:
        if arm == "b-red":
            perm = D.sattolo(len(toks), RED_SEED)
            assert (perm != np.arange(len(toks))).all()
            Ytr[arm] = D.gather(L[perm], idx)
        else:
            Ytr[arm] = Ytrue
    X_all = np.concatenate([reader.get(np.arange(a0, min(len(toks), a0 + 500)), ["X32"])["X32"].numpy() for a0 in range(0, len(toks), 500)])
    q_cols = locate_q_cols(X_all[:20], D.gather(np.asarray(B["q"])[sl][:20], idx[:20]))
    return dict(B=B, reader=reader, tokens=toks, idx=idx, valid=B["valid"][sl][:, :cfg.k_train], own_pos=B["own_pos"][sl], L=L, Ytrue=Ytrue, Ytr=Ytr, logs=logs, fold=fold, X_all=X_all,
                q_cols=q_cols, sl=sl)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    enforce_token(argv, a)
    cfg = cfg_from_args(a)
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)

    P = prepare_b(a, cfg, int(a.max_tokens))
    R2, FH = D.kit()
    R2.R0._ensure_taniteval_importable(a.navsim_ci)
    ci = FH.load_navsim_ci(a.navsim_ci)
    src_before = SD.digest_tensors({k: v for k, v in torch.load(a.a1_ckpt, map_location="cpu", weights_only=False)["model"].items()
                                    if k.startswith("core.decoder.") and k[len("core.decoder."):].split(".")[0] in SD.PIN_MODULES})
    template = SD.ScoreDec.from_checkpoint(a.a1_ckpt, n_heads=cfg.dec_heads)

    import copy
    make = lambda: copy.deepcopy(template)  # noqa: E731
    log(f"cache {len(P['tokens'])} tokens, folds {[int((P['fold'] == k).sum()) for k in range(cfg.n_folds)]}, arms {cfg.arms}")
    saved = train_models(cfg, P["reader"], P["fold"], P["Ytr"], P["valid"], make, P["X_all"], P["q_cols"])
    log("training pass done; OOF predictions")
    rec = {"arms": {}}
    S_all = oof_all(cfg, saved, P["reader"], P["fold"], P["valid"], P["X_all"], P["q_cols"], make)
    for arm in cfg.arms:
        S_by_step = S_all[arm]
        cell, table = cv5m_select(cfg, S_by_step, P["valid"], P["Ytrue"], P["own_pos"], P["logs"], ci)
        for m, sts in saved[arm].items():
            for step, st in sts.items():
                torch.save(st, os.path.join(a.out, "models", f"{arm}_s{cfg.seed}_m{m}_st{step}.pt"))
        np.savez(os.path.join(a.out, f"oof_{arm}_s{cfg.seed}.npz"), **{f"S_step{s}": v for s, v in S_by_step.items()})
        json.dump({"arm": arm, "seed": cfg.seed, "full_model_cell": cell, "table": table, "rule": "PREREG sec. 7 cv5m (5 folds, not nested); none eligible -> identity",
                   "written_before_any_heldout_token": True}, open(os.path.join(a.out, f"cv_select_{arm}_s{cfg.seed}.json"), "w"), indent=1, default=str)
        rec["arms"][arm] = {"cell": cell}
        log(f"{arm}: cv5m cell {cell}")
    src_after = SD.digest_tensors({k: v for k, v in torch.load(a.a1_ckpt, map_location="cpu", weights_only=False)["model"].items()
                                   if k.startswith("core.decoder.") and k[len("core.decoder."):].split(".")[0] in SD.PIN_MODULES})
    rec.update({"argv": argv, "argv_sha256": hashlib.sha256(json.dumps(argv).encode()).hexdigest(), "token": a.token or None, "wall_s": round(time.time() - t0, 1),
                "c_frozen": {"pinned_source_sha256_before": src_before, "after": src_after, "equal": src_before == src_after}, "a1_ckpt_sha256": sha256_file(a.a1_ckpt),
                "cfg": {k: getattr(cfg, k) for k in cfg.__slots__}, "torch": torch.__version__})
    json.dump(rec, open(os.path.join(a.out, f"run_record_b_s{cfg.seed}.json"), "w"), indent=1, default=str)
    print("ZZL7NS4B " + json.dumps({"seed": cfg.seed, "arms": rec["arms"]}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
