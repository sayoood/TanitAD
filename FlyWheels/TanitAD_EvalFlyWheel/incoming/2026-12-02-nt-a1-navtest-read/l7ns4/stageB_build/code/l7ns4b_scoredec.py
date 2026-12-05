"""l7ns4b_scoredec -- L7-NS-4 Stage B: ``score_dec``, the trainable COPY of A1's emitting decoder pass (PREREG_L7NS4_TRAINHEAD.md sec. 4, 6.2, 15 item 3).

THE MODULE LIST (pinned here, MEASURED from the A1 EMA-12,478 checkpoint's key list, ``ckpt_ema_12478.pt`` md5 0dcb5056..., read as pickle metadata only,
no tensor loaded; file:line = ``stack/tanitad/refs/refc.py`` at tip 483d691d):

    traj_proj      Linear(16 -> 384)              :1796  (``q = traj_proj(x_path)`` :2873)
    time_mlp       build_time_mlp(384)            :2021  (``te = time_mlp(t)`` :2874; the CONTROL path uses time_mlp, never time_embed)
    layers.0..3    CrossAttnLayer (cross over kv, cross_agent + agent_gate, bev_wp, film, mlp)   :1804 / :1605-1632
    r8_mod         PerCandidateModulation (4 x Linear(17 -> 768), phi = the per-candidate tag vector)   :2520 / refcv8_conditioning.py:376
    adaln.0..3     AdaLNModulation (Mish -> Linear(384 -> 768))   :2133   (A1 runs F4: ``--f4-adaln``)

NOT copied (they emit the fan or the confidence, so training them would move the fan and void every offline label): ``conf_head``, ``offset_head``, ``control_head``,
``cascade.*``, ``feat_proj``, ``cond_proj``, ``ctx_to_cond``, ``tgt_*``, ``ego_to_cond``, ``r8_rc_to_cond`` (all upstream of the cached ``kv`` / ``cond``), ``r8_sel``, ``r8_sub``.
Not present in A1 and therefore asserted ABSENT: ``layers.*.wp_index`` (WP-B), ``layers.*.box_gate`` (W-BOX), ``layers.*.bev_wp.offset_head``.

The emitting pass (A1 has BOTH ``cascade`` and ``adaln``, so it runs the second branch of ``_decode_ctrl``, :2883-2927):
    q = traj_proj(x_path) + time_mlp(t);  for i: q = layer_i(q, kv, cond, agents, pad, None, bev, x_path); q = r8_mod(i, q, phi); q = adaln_i(q, te);
    ``_r8_last_q = q`` after the LAST layer's adaln (:2907-2908), then ``cascade.emit`` and ``q = q.detach()`` (:2919).

⛔ ``score_dec.forward`` DOES NOT DETACH between layers.  A1's cascade cuts the query's graph after every layer (F3), so a literal copy would give layers 0-2, traj_proj,
time_mlp, r8_mod 0-2 and adaln 0-2 an EXACTLY ZERO gradient from a loss on the last layer's q: a built, tested and unreachable module group (CLAUDE.md class).  The detach
does not change any forward value, so the step-0 control (B-STEP0) is unaffected; ``test_reach_b`` pins the non-zero gradient on every group and a mutation that re-adds
the detach goes RED.

The decoder has no candidate-candidate interaction (every candidate query attends the scene on its own, ``refc.py:2787-2791``), so ``forward`` takes ANY subset of
candidates and a candidate's output does not depend on the others.
"""
from __future__ import annotations

import copy
import hashlib
from typing import Iterable

import torch
from torch import Tensor, nn

PIN_MODULES = ("traj_proj", "time_mlp", "layers", "r8_mod", "adaln")
NOT_COPIED = ("conf_head", "offset_head", "control_head", "cascade", "feat_proj", "cond_proj", "ctx_to_cond", "tgt_proj", "tgt_film", "ego_to_cond", "r8_rc_to_cond",
              "r8_rc_gate", "r8_sel", "r8_sub", "time_embed", "lat_to_anchor", "lon_to_anchor", "tac8_lat_to_anchor", "tac8_lon_to_anchor", "navc_gate", "anchors",
              "anchor_controls")
#: A1's EMA-12,478 decoder dims (MEASURED, key shapes): d 384, 4 layers, ff 1536 = 4 x d, traj 8 x 2, phi 17, BEV 96 x (120, 64), BEV sampler n_points 8.
A1_DIMS = {"d": 384, "n_layers": 4, "ff_mult": 4, "n_steps": 8, "d_phi": 17, "d_bev": 96, "n_points": 8}
#: n_heads is NOT recoverable from a state dict (shape-invariant); the source default is 8 (refc.py:503, :648), UNVERIFIED for A1's own config -> C-STEP0 judges it.
A1_N_HEADS = 8


def _refc():
    from tanitad.refs import refc  # noqa: WPS433  (the tip's stack/ must be on sys.path; the trainer runs from the gated tree)
    return refc


class ScoreDec(nn.Module):
    """The trainable copy.  Build with :meth:`from_decoder` (a live ``AnchoredDiffusionDecoder``) or :meth:`from_state` (a state dict of the pinned keys)."""

    def __init__(self, traj_proj: nn.Module, time_mlp: nn.Module, layers: nn.ModuleList, r8_mod: nn.Module, adaln: nn.ModuleList):
        super().__init__()
        self.traj_proj, self.time_mlp, self.layers, self.r8_mod, self.adaln = traj_proj, time_mlp, layers, r8_mod, adaln
        for i, ly in enumerate(self.layers):
            if getattr(ly, "wp_index", None) is not None or getattr(ly, "box_gate", None) is not None:
                raise ValueError(f"layer {i} carries wp_index / box_gate: not part of A1's pinned module list (refusing a copy that would silently drop it)")
            bw = getattr(ly, "bev_wp", None)
            if bw is not None and bw.offset_head is not None:
                raise ValueError(f"layer {i}'s bev_wp has learned offsets: not part of A1's pinned module list")
        if len(self.layers) != len(self.adaln) or len(self.layers) != len(self.r8_mod.proj):
            raise ValueError("layers / adaln / r8_mod disagree on the layer count")

    # ------------------------------------------------------------------------------------------------ construction
    @classmethod
    def from_decoder(cls, dec: nn.Module) -> "ScoreDec":
        """Deep copy of the live decoder's pinned modules (fresh storage: C-FROZEN's aliasing mutation is the non-deep-copy)."""
        if getattr(dec, "adaln", None) is None or getattr(dec, "r8_mod", None) is None:
            raise ValueError("the decoder has no adaln / r8_mod: it is not an A1-class (F4 + refcv8) build")
        if dec.wp_index_cfg is not None and bool(getattr(dec.wp_index_cfg, "enable", False)):
            raise ValueError("WP-B is on: A1 has none")
        return cls(*(copy.deepcopy(getattr(dec, k)) for k in PIN_MODULES))

    @classmethod
    def from_state(cls, sd: dict, *, d: int, n_layers: int, ff_mult: int, n_steps: int, d_phi: int, d_bev: int, n_points: int, n_heads: int, bev_grid=None) -> "ScoreDec":
        """Build the pinned modules with the REAL classes from dims, then load ``sd`` (keys relative to ``core.decoder.``) STRICTLY."""
        R = _refc()
        layers = nn.ModuleList(R.CrossAttnLayer(d, n_heads, d, ff_mult, cross_agent=True) for _ in range(n_layers))
        for ly in layers:
            ly.bev_wp = R.bevc.BEVWaypointSampler(R.bevc.BEVCouplingConfig(enable=True, d_model=d, d_bev=d_bev, n_points=n_points, learned_offsets=False,
                                                                   **({} if bev_grid is None else {"grid": bev_grid})))
        m = cls(nn.Linear(n_steps * 2, d), R.rs.build_time_mlp(d), layers, R.r8c.PerCandidateModulation(n_layers, d, d_phi),
                nn.ModuleList(R._rv6.AdaLNModulation(d, d, zero_init=False) for _ in range(n_layers)))
        keys = {k for k in sd if k.split(".")[0] in PIN_MODULES}
        missing, unexpected = m.load_state_dict({k: sd[k] for k in keys}, strict=False)
        if missing or unexpected:
            raise ValueError(f"score_dec state mismatch: missing {sorted(missing)[:4]} unexpected {sorted(unexpected)[:4]}")
        return m

    @classmethod
    def from_checkpoint(cls, path: str, n_heads: int = A1_N_HEADS, dims: dict | None = None) -> "ScoreDec":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        pre = "core.decoder."
        dec_sd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        return cls.from_state(dec_sd, n_heads=n_heads, **(dims or A1_DIMS))

    # ------------------------------------------------------------------------------------------------ forward
    def forward(self, x_wp: Tensor, kv: Tensor, cond: Tensor, agents: Tensor | None, agent_pad: Tensor | None, bev: Tensor | None, phi: Tensor, t: Tensor,
                detach_between_layers: bool = False) -> Tensor:
        """``x_wp`` [B, N, S, 2] metres (the EMITTED fan's rows, or at B-STEP0 the pass's own input), ``kv`` [B, P, d], ``cond`` [B, d], ``agents`` [B, M, d], ``agent_pad`` [B, M],
        ``bev`` [B, d_bev, X, Y], ``phi`` [B, N, d_phi], ``t`` [B] (the emitting pass's timestep).  -> q [B, N, d]: the emitting pass's per-candidate query after the last adaln.
        ``detach_between_layers`` exists ONLY to build the deliberate-regression arm (A1's own cascade behaviour)."""
        b, n = x_wp.shape[:2]
        q = self.traj_proj(x_wp.reshape(b, n, -1))
        te = self.time_mlp(t.reshape(-1).to(torch.float32)).to(q.dtype)
        q = q + te.reshape(-1, 1, q.shape[-1])
        te3 = te.reshape(-1, 1, q.shape[-1])
        for i, layer in enumerate(self.layers):
            q = layer(q, kv, cond, agents, agent_pad, None, bev, x_wp)
            q = self.r8_mod(i, q, phi)
            q = self.adaln[i](q, te3)
            if detach_between_layers and i < len(self.layers) - 1:
                q = q.detach()
        return q

    def forward_split(self, x_wp: Tensor, kv: Tensor, cond: Tensor, agents, agent_pad, bev, phi: Tensor, t: Tensor, n_base: int) -> Tensor:
        """The SAME function as :meth:`forward`, run in A1's own two candidate passes (the base ``[:n_base]`` and the extras ``[n_base:]``, each CONTIGUOUS), as ``_r8_split`` does
        (``refc.py:2784-2814``).  Used ONLY by the C-STEP0 control: the GEMM shape picks other kernels, and MEASURED on the rig a single 149-wide pass differs from A1's split passes
        by 1.1e-5 (CPU, fp32) -- above the card's 1e-5 -- while the split form reproduces it to the kernel's own rounding."""
        parts = []
        for sl in (slice(0, n_base), slice(n_base, None)):
            if x_wp[:, sl].shape[1]:
                parts.append(self.forward(x_wp[:, sl].contiguous(), kv, cond, agents, agent_pad, bev, phi[:, sl].contiguous(), t))
        return torch.cat(parts, 1)

    def groups(self) -> dict:
        """{group name: [param names]} -- the reachability tests walk these (every group must read a non-zero gradient)."""
        out = {}
        for n, _ in self.named_parameters():
            g = n.split(".")[0] + ("." + n.split(".")[1] if n.split(".")[0] in ("layers", "adaln") else "")
            out.setdefault(g, []).append(n)
        return out


# --------------------------------------------------------------------------------------------------------------------- C-FROZEN
def digest_tensors(sd: dict, keys: Iterable[str] | None = None) -> str:
    """sha256 over (name, dtype, shape, bytes) of the named tensors, in sorted name order."""
    h = hashlib.sha256()
    for k in sorted(keys if keys is not None else sd):
        v = sd[k].detach().cpu().contiguous()
        h.update(f"{k}|{v.dtype}|{tuple(v.shape)}|".encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def pinned_source_state(dec: nn.Module) -> dict:
    """The SOURCE tensors the copy was taken from (live references, so an aliasing copy would move their digest)."""
    return {f"{m}.{k}": v for m in PIN_MODULES for k, v in getattr(dec, m).state_dict().items()}
