"""l7ns4_head -- L7-NS-4 Stage A: the per-term selection head, its loss, the fixed aggregator and the pick rule (PREREG_L7NS4_TRAINHEAD.md sec. 3.1, 6.1).

Pure torch / numpy; imports nothing from the scorer or the metric cache (C-LEAKIN).  Labels are an INPUT array [N, K, 7] in the order TERMS + ("pdms",).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

TERMS = ("nc", "dac", "ttc", "c", "ep", "ddc")          # head output order (sec. 6.1); channel 6 of the label array is pdms
PICK_TERMS = ("nc", "dac", "ttc", "c", "ep")             # DDC is an auxiliary and never enters the pick (sec. 3.1)
N_FEATURES = 407
ARMS = ("a-sub", "a-pdms", "a-red")


@dataclass(frozen=True, slots=True)
class HeadCfg:
    """Every lever is a declared field with NO default (G-HYG: ``from_dict`` refuses an unknown key and a missing one; frozen+slots refuse attribute adds)."""
    arm: str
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
    lr: float
    wd: float
    batch_tokens: int
    epochs: int
    saved_epochs: tuple
    hidden1: int
    hidden2: int
    dropout: float
    rank_key: str

    @classmethod
    def from_dict(cls, d: dict) -> "HeadCfg":
        names = {f.name for f in dataclasses.fields(cls)}
        extra = sorted(set(d) - names)
        if extra:
            raise ValueError(f"HeadCfg refuses undeclared attributes {extra} (G-HYG)")
        missing = sorted(names - set(d))
        if missing:
            raise ValueError(f"HeadCfg: declared levers without a value {missing} (no enabling default exists)")
        d = dict(d)
        d["m_grid"] = tuple(float(x) for x in d["m_grid"])
        d["saved_epochs"] = tuple(int(x) for x in d["saved_epochs"])
        if d["arm"] not in ARMS:
            raise ValueError(f"arm {d['arm']!r} not in {ARMS}")
        return cls(**d)

    def weights(self) -> dict:
        return {"nc": self.w_nc, "dac": self.w_dac, "ttc": self.w_ttc, "c": self.w_c, "ep": self.w_ep, "ddc": self.w_ddc}

    @property
    def n_out(self) -> int:
        return 1 if self.arm == "a-pdms" else len(TERMS)


class Head(nn.Module):
    """z-score (fitting-row statistics, stored as buffers) -> LayerNorm(407) -> Linear 512 -> GELU -> Dropout -> Linear 256 -> GELU -> Linear n_out."""

    def __init__(self, cfg: HeadCfg, mu: np.ndarray, sd: np.ndarray):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(np.asarray(mu, np.float32)))
        self.register_buffer("sd", torch.as_tensor(np.maximum(np.asarray(sd, np.float32), 1e-6)))
        self.net = nn.Sequential(nn.LayerNorm(N_FEATURES), nn.Linear(N_FEATURES, cfg.hidden1), nn.GELU(), nn.Dropout(cfg.dropout),
                                 nn.Linear(cfg.hidden1, cfg.hidden2), nn.GELU(), nn.Linear(cfg.hidden2, cfg.n_out))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)

    @property
    def last(self) -> nn.Linear:
        return self.net[-1]


def qfl(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Quality focal loss (REFe's form): -|y - p|^gamma * [y log p + (1 - y) log(1 - p)], per element (no reduction)."""
    p = torch.sigmoid(logits)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (target - p).abs().pow(gamma) * bce


def head_loss(cfg: HeadCfg, logits: torch.Tensor, Y: torch.Tensor, valid: torch.Tensor) -> tuple:
    """-> (total, {term: mean loss}).  ``Y`` [B, K, 7], ``valid`` [B, K] float.  Mean over valid candidates.  a-sub / a-red: five pick terms + the DDC auxiliary,
    each with its declared weight; a-pdms: ONE output, BCE on the soft PDMS target."""
    den = valid.sum().clamp_min(1.0)
    per = {}
    if cfg.arm == "a-pdms":
        e = nn.functional.binary_cross_entropy_with_logits(logits[..., 0], Y[..., 6], reduction="none")
        per["pdms"] = (e * valid).sum() / den
        return per["pdms"], per
    w = cfg.weights()
    loss = logits.sum() * 0.0
    for j, t in enumerate(TERMS):
        e = qfl(logits[..., j], Y[..., j], cfg.gamma)
        per[t] = (e * valid).sum() / den
        loss = loss + w[t] * per[t]                      # the line T-REACH-A's mutation deletes
    return loss, per


def expected_pdms(p: torch.Tensor | np.ndarray):
    """NAVSIM v1.1: NC x DAC x (5 TTC + 2 C + 5 EP) / 12.  ``p`` [..., >= 5] in TERMS order (a probability for each term, or the TRUE sub-scores)."""
    nc, dac, ttc, c, ep = (p[..., i] for i in range(5))
    return nc * dac * (5.0 * ttc + 2.0 * c + 5.0 * ep) / 12.0


def pick_positions(S: np.ndarray, valid: np.ndarray, m: float, own_pos: np.ndarray) -> np.ndarray:
    """Position (0..K-1) of the picked candidate inside the rank-sorted top-K.  c* = argmax S over valid positions (ties -> the earlier position = the better rank),
    switch from ``own_pos`` only if S(c*) - S(own) > m; m = +inf -> own (C-ID)."""
    S = np.where(valid, np.asarray(S, np.float64), -np.inf)
    cstar = S.argmax(1)
    ar = np.arange(len(S))
    if not np.isfinite(m):
        return np.asarray(own_pos, np.int64).copy()
    sw = (S[ar, cstar] - S[ar, own_pos]) > m
    return np.where(sw, cstar, own_pos).astype(np.int64)


def make_optimizer(cfg: HeadCfg, model: Head) -> torch.optim.Optimizer:
    """The ONE place the optimiser is built (G-DVB reads lr / weight decay / betas back from the object this returns)."""
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.999), weight_decay=cfg.wd)


def fit_head(cfg: HeadCfg, X: np.ndarray, Y: np.ndarray, valid: np.ndarray, seed: int, hooks: dict | None = None, loss_fn=None) -> dict:
    """Fit on top-K_train rows.  X [N, K, F] f32, Y [N, K, 7] f32, valid [N, K] bool.  Returns {epoch: state_dict (cpu)} for ``cfg.saved_epochs`` (epoch 0 = init).
    Deterministic given ``seed`` (init, shuffle, dropout).  ``hooks['after_step'](model, step)`` lets the reachability tests read gradients."""
    torch.manual_seed(int(seed))
    gen = torch.Generator().manual_seed(int(seed))
    rows = X[valid]
    mu, sd = rows.mean(0), rows.std(0)
    model = Head(cfg, mu, sd)
    opt = make_optimizer(cfg, model)
    Xt, Yt, Vt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(Y, dtype=torch.float32), torch.as_tensor(valid, dtype=torch.float32)
    saved = {}
    if 0 in cfg.saved_epochs:
        saved[0] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    n, step = len(Xt), 0
    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for a in range(0, n, cfg.batch_tokens):
            ix = perm[a:a + cfg.batch_tokens]
            logits = model(Xt[ix])
            loss, per = (loss_fn or head_loss)(cfg, logits, Yt[ix], Vt[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if hooks and "after_backward" in hooks:
                hooks["after_backward"](model, per, step)
            opt.step()
            step += 1
        if ep in cfg.saved_epochs:
            saved[ep] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return saved


def build_model(cfg: HeadCfg, state: dict) -> Head:
    m = Head(cfg, np.zeros(N_FEATURES, np.float32), np.ones(N_FEATURES, np.float32))
    m.load_state_dict(state)
    return m.eval()


@torch.no_grad()
def predict_probs(model: Head, X: np.ndarray, chunk: int = 512) -> np.ndarray:
    """sigmoid outputs [N, K, n_out] (float32)."""
    model.eval()
    out = []
    for a in range(0, len(X), chunk):
        out.append(torch.sigmoid(model(torch.as_tensor(X[a:a + chunk], dtype=torch.float32))).numpy())
    return np.concatenate(out) if out else np.zeros((0, X.shape[1], model.last.out_features), np.float32)


def scores_from_probs(cfg: HeadCfg, P: np.ndarray) -> np.ndarray:
    """The pick score S [N, K]: the fixed aggregator on the five pick terms (a-sub / a-red), or the single PDMS output (a-pdms)."""
    if cfg.arm == "a-pdms":
        return P[..., 0].astype(np.float64)
    return expected_pdms(P[..., :5].astype(np.float64))
