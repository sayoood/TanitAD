"""B-F2 (PREREG_VAGT_FORECAST.md sec 3 and 13): the VAGT agent head with history.

The parent head (`vagt/build/agent_head.py`, imported READ-ONLY, never copied, never edited) is extended by subclass.
  hist_frames = 0 : EXACTLY the parent head (same parameters, same init stream, same outputs, bit for bit).  forward(ctx [B,T,D]).
  hist_frames = 3 : forward(ctx [B,3,T,D], ego [B,3,3]).  Slot order is FIXED: slot 0 = t0, slot 1 = t0 - 0.5 s, slot 2 = t0 - 1.0 s.
                    keys = concat over the 3 slots of  ctx_t + e_time[t] + W_ego(ego_t)   (sec 3), ego_t = (dx, dy, dyaw) of frame t
                    relative to t0 (slot 0 is (0,0,0) by construction; W_ego still applies to it, so its bias is the "t0" offset).
                    Everything else (queries, depth, width, heads, outputs, loss, BEV range) is the parent's, unchanged.
  hist_ego   = 0/1: 1 adds W_ego (Linear 3 -> ctx_dim, with bias); 0 builds no W_ego and forward() must get ego=None.
Added parameters at ctx_dim 256: e_time 3*256 = 768, W_ego 3*256 + 256 = 1,024 -> 1,792 (the card's ESTIMATE; `built_facts()["n_hist_params"]` is the measure).
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.dont_write_bytecode = True          # never write a __pycache__ into the parent's (frozen, in-use) build dir
_PARENT = str(Path(__file__).resolve().parents[2] / "build")
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import torch  # noqa: E402
from torch import nn  # noqa: E402

import agent_head as AH  # noqa: E402  (parent, read-only)

N_SLOTS = 3                              # t0, t0 - 0.5 s, t0 - 1.0 s
SLOT_OFFSETS_S = (0.0, -0.5, -1.0)


@dataclasses.dataclass(frozen=True)
class ForecastConfig(AH.VagtConfig):
    hist_frames: int = 0                 # 0 = the parent head; 3 = this card
    hist_ego: int = 0                    # 1 = measured ego motion enters the keys (every arm of the card)

    def __post_init__(self):
        super().__post_init__()
        if self.hist_frames not in (0, N_SLOTS):
            raise ValueError(f"hist_frames {self.hist_frames} not in (0, {N_SLOTS})")
        if self.hist_ego not in (0, 1):
            raise ValueError(f"hist_ego {self.hist_ego} not in (0, 1)")
        if self.hist_frames == 0 and self.hist_ego:
            raise ValueError("hist_ego=1 needs hist_frames=3 (the parent single-frame head has no ego input)")


class ForecastHead(AH.VagtHead):
    def __init__(self, cfg: ForecastConfig):
        super().__init__(cfg)            # parent parameters first, from the parent's own stream position: identical to AH.VagtHead(cfg)
        self.e_time = None
        self.w_ego = None
        if cfg.hist_frames:
            self.e_time = nn.Parameter(torch.zeros(cfg.hist_frames, cfg.ctx_dim))
            nn.init.trunc_normal_(self.e_time, std=0.02)
            if cfg.hist_ego:
                self.w_ego = nn.Linear(3, cfg.ctx_dim)

    def keys(self, ctx: torch.Tensor, ego: torch.Tensor | None = None) -> torch.Tensor:
        """[B,3,T,D] (+ [B,3,3]) -> [B, 3T, D]: the cross-attention keys of sec 3."""
        F = self.cfg.hist_frames
        if ctx.dim() != 4 or ctx.shape[1] != F:
            raise ValueError(f"hist_frames={F} needs ctx [B,{F},T,D]; got {tuple(ctx.shape)}")
        k = ctx + self.e_time[None, :, None, :]
        if self.cfg.hist_ego:
            if ego is None or tuple(ego.shape) != (ctx.shape[0], F, 3):
                raise ValueError(f"hist_ego=1 needs ego [B,{F},3]; got {None if ego is None else tuple(ego.shape)}")
            k = k + self.w_ego(ego.to(ctx.dtype))[:, :, None, :]
        elif ego is not None:
            raise ValueError("hist_ego=0 takes no ego input")
        return k.reshape(ctx.shape[0], F * ctx.shape[2], ctx.shape[3])

    def forward(self, ctx: torch.Tensor, ego: torch.Tensor | None = None) -> dict:
        if not self.cfg.hist_frames:
            if ego is not None or ctx.dim() != 3:
                raise ValueError("hist_frames=0 is the parent head: forward(ctx [B,T,D]) only")
            return super().forward(ctx)
        return super().forward(self.keys(ctx, ego))

    def built_facts(self) -> dict:
        f = super().built_facts()
        n_hist = sum(p.numel() for p in (self.e_time, *(self.w_ego.parameters() if self.w_ego is not None else ())) if p is not None)
        f.update({"hist_frames": int(self.cfg.hist_frames), "hist_ego": int(self.cfg.hist_ego), "e_time_built": self.e_time is not None,
                  "w_ego_built": self.w_ego is not None, "n_hist_params": int(n_hist),
                  "e_time_shape": None if self.e_time is None else list(self.e_time.shape)})
        return f


def build_forecast_head(cfg: ForecastConfig) -> ForecastHead:
    """same contract as AH.build_head: its OWN seeded stream, the global RNG restored."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(cfg.seed))
        return ForecastHead(cfg)
