"""ACTCONS-RH (`--w-act-cons W`, `--act-cons-probe P`, `--act-cons-probe-sha256 H`, `--act-cons-max M`; card PREREG_V8F_PROOF_ADD157 section 2): the kinematic consistency term
of PROOF-76 / PROOF-80 ported onto the RH trainer, read through a FROZEN linear level-2 gap probe instead of the supervised lead head (RH has none).

A TRAINING-ONLY term. It adds no module, no parameter, no state-dict key and no config field: the model and the checkpoint are exactly the base tree's; the trainer calls
:func:`apply_act_cons` after ``model.loss`` and adds ``W * term`` to the total in ONE line. Nothing runs at inference; the probe is a plain tensor loaded from a file, not a parameter.

What the term teaches. With g the lead gap, T a horizon and d an offset of the ego acceleration, for a lead that keeps its motion  g_T(do(a + d)) = g_T(do(a)) - 0.5 d T^2.
For each valid (sample, start frame s in {0, 2, 4}) the level-2 predictor is rolled 5 steps (2.0 s at stride 2) from the DETACHED level-2 state of frame s, with ``HJEPAStack.rollout`` at
context 1 (the context of card ADD155's A4 read), twice: under the macro actions of the logged level-1 actions of transitions s .. s+9 (no gradient: the reference) and under the macro actions of the
same actions with ONE offset d [m/s^2] per sample on the acceleration channel (gradient). The frozen probe g(z) = w . z + b reads the gap at level-2 steps 3 (T = 1.2 s) and 5 (T = 2.0 s);
term = mean over the valid (sample, start) pairs and the two times of | g(z_off) - g(z_ref) + 0.5 d T^2 |, in metres. The gradient reaches the level-2 predictor, the level-2 macro-action
encoder and the level-1 action embedding only; everything else receives exactly 0.0 from this term."""
from __future__ import annotations

import hashlib
import math

import torch
from torch import Tensor

from tanitad.models import v8f_mini as M

ACT_CONS_MAX_DEFAULT = 1.5                 # m/s^2: the half-width of the offset range (card section 2)
L1_SPAN = 10                               # level-1 transitions under one rollout (2.0 s on the 0.2 s grid)
L2_K = 5                                   # level-2 steps (stride 2): L1_SPAN / stride
START_STRIDE = 2                           # start frames 0, 2, 4, .. (level-2 aligned)
CONTEXT = 1                                # rollout context (ADD155 A4 read; planning context, App. E)
SPEED_MULT = 2.0                           # valid needs ego speed at frame s >= SPEED_MULT * max [m/s] (no standstill inside the 2.0 s rollout)
GAP_LO_M, GAP_HI_M = 0.0, 60.0             # valid needs a label gap in this range [m], inclusive
STEP_S = 0.4                               # one level-2 step [s]
#: (1-based level-2 step, horizon T [s]) the probe reads
T_READS = ((3, 1.2), (5, 2.0))
GEN_SALT = 0x41435448                      # "ACTH": domain separation of the dedicated offset generator from every other stream (and from ACTCONS's 0x41435443)
PROBE_SCHEMA = "actcons-rh-probe-v1"


def valid_starts(n_frames: int) -> list:
    """Start frames s with s + L1_SPAN <= n_frames - 1, stepping START_STRIDE (F = 16: [0, 2, 4])."""
    return list(range(0, int(n_frames) - L1_SPAN, START_STRIDE))


def draw_offsets(seed: int, step: int, n: int, max_off: float) -> Tensor:
    """One offset d ~ U(-max, +max) [m/s^2] per sample, float32 [n], from a DEDICATED generator seeded from the run seed and the step (fresh per step: a resumed run draws the same offsets;
    the global RNG is untouched)."""
    g = torch.Generator().manual_seed((int(seed) * 1_000_003 + int(step)) ^ GEN_SALT)
    return (torch.rand(int(n), generator=g, dtype=torch.float32) * 2.0 - 1.0) * float(max_off)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def save_probe(path: str, w: Tensor, b: float, meta: dict) -> str:
    """Write a probe file (w [D] float32, b float, meta) and return its sha256."""
    torch.save({"schema": PROBE_SCHEMA, "w": torch.as_tensor(w, dtype=torch.float32).detach().cpu().clone(), "b": float(b), "meta": dict(meta)}, path)
    return file_sha256(path)


def load_probe(path: str, declared_sha256: str | None, wm_dim: int, init_sha256: str | None) -> dict:
    """Load and CHECK the frozen probe. Raises ValueError with the reason (the trainer turns it into a G-DVB refusal):
    the file's sha256 must equal the declared one; the schema, a finite w of width ``wm_dim`` and a finite b; the probe's ``meta.base_sha256`` must equal the init checkpoint's sha256
    (a probe fitted on another model's L2 space reads nothing), or be None when the run has no init checkpoint (synthetic / from scratch)."""
    if not path:
        raise ValueError("no --act-cons-probe")
    sha = file_sha256(path)
    if not declared_sha256:
        raise ValueError(f"--act-cons-probe {path} without --act-cons-probe-sha256 (the file's sha256 is {sha})")
    if sha != declared_sha256:
        raise ValueError(f"--act-cons-probe {path}: file sha256 {sha} != declared {declared_sha256}")
    p = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(p, dict) or p.get("schema") != PROBE_SCHEMA:
        raise ValueError(f"--act-cons-probe {path}: schema {p.get('schema') if isinstance(p, dict) else type(p)} != {PROBE_SCHEMA}")
    w = torch.as_tensor(p["w"], dtype=torch.float32)
    if w.dim() != 1 or int(w.shape[0]) != int(wm_dim):
        raise ValueError(f"--act-cons-probe {path}: w has shape {tuple(w.shape)}, the world model's level-2 width is {wm_dim}")
    if not (bool(torch.isfinite(w).all()) and math.isfinite(float(p["b"])) and float(w.abs().sum()) > 0.0):
        raise ValueError(f"--act-cons-probe {path}: w / b not finite or w all zero")
    base = (p.get("meta") or {}).get("base_sha256")
    if base != init_sha256:
        raise ValueError(f"--act-cons-probe {path}: fitted on base {base}, the run starts from {init_sha256}: a probe of another L2 space reads nothing")
    return {"w": w, "b": float(p["b"]), "sha256": sha, "path": path, "meta": dict(p.get("meta") or {})}


def check_buildable(cfg, model) -> list:
    """The reasons this term cannot run on the BUILT model (empty = fine): a 3-level world model with pointwise upper encoders (wm_k 1), level-2 stride dividing L1_SPAN into L2_K steps,
    level-1 action width 2 (acc, yaw), a window the rollout fits, no predictor dropout."""
    bad = []
    wm = getattr(model, "wm", None)
    if wm is None:
        return ["act_cons needs the world model (--wm a / b): the term rolls its level-2 predictor"]
    st = wm.stack
    if st.n_levels < 2:
        bad.append(f"act_cons needs >= 2 world-model levels, built {st.n_levels}")
        return bad
    if int(st.cfg[1].stride) * L2_K != L1_SPAN:
        bad.append(f"act_cons needs level-2 stride {L1_SPAN // L2_K} ({L2_K} level-2 steps over {L1_SPAN} level-1 transitions), built {st.cfg[1].stride}")
    if int(st.cfg[1].window) != 1 or wm.enc1 is not None:
        bad.append("act_cons needs pointwise encoders (--wm-k 1): the start state is encoders[0](z1[s]) of frame s alone")
    if int(st.cfg[0].action_dim) != 2:
        bad.append(f"act_cons needs the level-1 action width 2 (acc, yaw), built {st.cfg[0].action_dim}")
    if not valid_starts(cfg.hmax):
        bad.append(f"act_cons needs a window of at least {L1_SPAN + 1} frames (hmax {cfg.hmax})")
    for lv in (0, 1):
        pd = float(getattr(st.cfg[lv], "pred_dropout", 0.0) or 0.0)
        if pd != 0.0:
            bad.append(f"act_cons needs predictors without dropout (level {lv + 1} pred_dropout {pd}): the two rollouts would use different masks")
    return bad


def build_record(w: float, max_off: float, cfg, model, probe: dict) -> dict:
    """What the term was BUILT as, read from the model, the config and the LOADED probe (the G-DVB 'built' side; ``info["act_cons"]``)."""
    st = model.wm.stack
    return {"w_act_cons": float(w), "act_cons_max": float(max_off), "level": 2, "l2_k": L2_K, "l1_span": L1_SPAN, "l2_stride": int(st.cfg[1].stride), "context": CONTEXT,
            "starts": valid_starts(cfg.hmax), "reads": [list(r) for r in T_READS], "speed_bound_mps": float(max_off) * SPEED_MULT, "gap_range_m": [GAP_LO_M, GAP_HI_M],
            "acc_scale": float(M.WM_ACC_SCALE), "act_cons_probe": probe["path"], "act_cons_probe_sha256": probe["sha256"], "probe_width": int(probe["w"].shape[0]),
            "probe_base_sha256": probe["meta"].get("base_sha256"), "probe_meta": {k: v for k, v in probe["meta"].items() if k != "clips"},
            "start_state_detached": True, "probe_is_parameter": False}


def window_lead_gap(batch: dict, gap_rows: "object", off: "object", n: "object") -> Tensor:
    """[B, F] float32 lead gap [m] of every WINDOW frame (NaN = no lead / no label), looked up by the sample's clip index and cache step from the label join's row-aligned ``lead_gap``
    (``off[ci] + j``; frames before the clip's start are clamped and are masked by ``frame_ok``). Run BEFORE any ego stage (with DAgger off nothing rewrites ``ci`` / ``t``)."""
    import numpy as np
    ci = batch["ci"].cpu().numpy().astype(np.int64)
    t = batch["t"].cpu().numpy().astype(np.int64)
    F = int(batch["frame_ok"].shape[1])
    j = t[:, None] - F + 1 + np.arange(F)[None, :]
    j = np.clip(j, 0, np.asarray(n)[ci][:, None] - 1)
    rows = np.asarray(off)[ci][:, None] + j
    return torch.as_tensor(np.asarray(gap_rows, np.float32)[rows])


def valid_mask(batch: dict, starts: list, max_off: float) -> Tensor:
    """[B, S] bool: a label lead at frame s (gap finite in [0, 60] m), a REAL frame s, and ego speed at frame s (``p10f[..., 0]``, m/s) >= max * 2.0."""
    gap = batch["ac_gap"].float()
    sp = batch["p10f"][..., 0].float()
    fok = batch["frame_ok"].bool()
    cols = []
    for s in starts:
        g = gap[:, s]
        cols.append(torch.isfinite(g) & (g >= GAP_LO_M) & (g <= GAP_HI_M) & fok[:, s] & (sp[:, s] >= float(max_off) * SPEED_MULT))
    return torch.stack(cols, 1)


def macro_actions(st, a_sc: Tensor) -> Tensor:
    """Level-2 macro actions of ``L1_SPAN`` scaled level-1 actions ``a_sc`` [N, L1_SPAN, 2] -> [N, L2_K, A2]: the stack's own level-2 path (``act_embed`` then ``macro_encoders[0]`` over groups of
    the level-2 stride), i.e. what ``HJEPAStack.encode`` computes for level 2 with a pointwise encoder (``lo = 0``). A test pins equality with ``encode(..).act[1]``."""
    e = st.act_embed(a_sc)
    s2 = int(st.cfg[1].stride)
    return st.macro_encoders[0](e.reshape(e.shape[0], L2_K, s2, e.shape[-1]))


def act_cons_term(model, adapt: Tensor, batch: dict, d: Tensor, max_off: float, probe: dict) -> dict:
    """The term on one batch. ``adapt`` [B, F, n_tok, d] (the loss's own adapter tokens), ``batch`` with act / p10f / frame_ok / ac_gap, ``d`` [B] offsets [m/s^2], ``probe`` from :func:`load_probe`.
    Returns ``term`` (scalar, metres; exactly 0.0 with NO graph when nothing is valid), ``n_valid`` (valid (sample, start) pairs), ``n_rows`` (samples with >= 1 valid start). Float32, autocast off."""
    wm = model.wm
    st = wm.stack
    dev = adapt.device
    with torch.autocast(device_type=dev.type, enabled=False):
        starts = valid_starts(adapt.shape[1])
        valid = valid_mask(batch, starts, max_off).to(dev)                          # [B, S]
        rows = valid.any(1)
        n_valid = valid.sum().to(torch.float32)
        if not bool(rows.any()):
            z0 = torch.zeros((), dtype=torch.float32, device=dev)
            return {"term": z0, "n_valid": n_valid, "n_rows": z0.clone()}
        with torch.no_grad():
            z1 = wm.z1(adapt.detach()[rows].float()).float()                        # [Br, F, D]: no gradient into the adapter / projection
            z2s = torch.stack([st.encoders[0](z1[:, s]) for s in starts], 0)          # [S, Br, D]: the level-2 START states, no gradient
        a_all = wm.scale_actions(batch["act"].to(dev)[rows].float())                 # [Br, F, 2] the WM's action units
        a_sub = torch.stack([a_all[:, s:s + L1_SPAN] for s in starts], 0)          # [S, Br, 10, 2]: transitions s .. s+9 (the action of j -> j+1 is the action at j)
        dr = d.to(dev).float()[rows]
        off = torch.stack([dr / float(M.WM_ACC_SCALE), torch.zeros_like(dr)], -1)    # [Br, 2]: d / WM_ACC_SCALE on the acceleration channel, yaw unchanged
        S, Br = a_sub.shape[:2]
        flat = lambda x: x.reshape(S * Br, *x.shape[2:])                             # noqa: E731
        with torch.no_grad():
            ref = st.rollout(2, flat(z2s), macro_actions(st, flat(a_sub)), context=CONTEXT)                          # [S*Br, K, D] reference
        rolled = st.rollout(2, flat(z2s), macro_actions(st, flat(a_sub + off[None, :, None, :])), context=CONTEXT)  # with gradient
        w = probe["w"].to(dev)
        vr = valid[rows].T.float().reshape(S * Br)                                   # [S*Br]
        dd = dr[None, :].expand(S, Br).reshape(S * Br)
        tot = rolled.new_zeros(())
        for k, T in T_READS:
            g_ref = ref[:, k - 1] @ w + probe["b"]
            g_off = rolled[:, k - 1] @ w + probe["b"]
            resid = g_off - g_ref + 0.5 * dd * (T ** 2)
            tot = tot + (resid.abs() * vr).sum()
        term = tot / (len(T_READS) * n_valid.clamp_min(1.0))
    return {"term": term, "n_valid": n_valid, "n_rows": rows.sum().to(torch.float32)}


def apply_act_cons(T: dict, model, out: dict, batch: dict, w: float, d: Tensor, max_off: float, probe: dict) -> dict:
    """THE one place the term enters the loss (the loop and the G-LIVE probe both call it). Adds ``w * term`` to ``T["total"]`` and logs ``act_cons`` / ``act_cons_n``.
    Raises RuntimeError ``ZZACT-CONS-NOT-APPLIEDZZ`` when valid pairs exist but the total did not change object or the term carries no graph (a deleted or detached line)."""
    r = act_cons_term(model, out["adapt"], batch, d, max_off, probe)
    before = T["total"]
    T["total"] = before + w * r["term"]                                              # <- the line the mutation test deletes
    T["act_cons"], T["act_cons_n"] = r["term"].detach(), r["n_valid"].detach()
    if float(r["n_valid"]) > 0.0 and (T["total"] is before or not r["term"].requires_grad):
        raise RuntimeError(f"ZZACT-CONS-NOT-APPLIEDZZ: --w-act-cons {w} with {float(r['n_valid'])} valid pairs but the term did not reach the total with a graph")
    return r
