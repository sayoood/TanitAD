"""ACTCONS-VEC (`--act-cons-target vector`; card PREREG_V8F_PROOF_ADD184): the level-2 action-consistency term with a VECTOR (direction-space) target.

A TRAINING-ONLY term, as ADD157 / ADD180: no module, no parameter, no state-dict key; nothing runs at inference; the probe is a plain tensor loaded from a file.

The scalar term (ADD157 / ADD182) pins one projection: resid = w . (z_off - z_ref) + 0.5 d T^2, term = mean |resid|. This form pins the whole imagined change. With the U2 probe
(``meta.probe_form`` == ``u_response_direction``, b == 0; w = u / (|u|^2 c)) the target direction is beta = w / |w|^2 (so w . beta = 1) and, for a lead that keeps its motion,
z_off - z_ref = -0.5 d T^2 beta. For each valid (sample, start) pair and each read (level-2 steps 3 and 5, T = 1.2 s and 2.0 s):

    r   = (z_off - z_ref) + 0.5 d T^2 beta                       [wm_dim]
    par = w . r                                                   (= the scalar residual, exactly: w . beta = 1)
    r_perp = r - par beta ;  perp2 = |w|^2 |r_perp|^2             (metres^2; the part of r orthogonal to beta, in the same units as par)
    per = sqrt(par^2 + perp2 + EPS^2)                             (= |r| / |beta|, EPS = 1e-6 m so the gradient exists at r = 0)

term = mean of ``per`` over valid pairs and the two reads. Decomposition: per^2 = par^2 + perp2 (+ EPS^2), so term >= the scalar term, with equality when r_perp = 0. The gradient of ``per``
with respect to z_off has norm |w| for any r != 0 (the scalar form's per-pair stiffness); only its direction differs (r / |r| instead of beta / |beta|).

The valid set, the offsets, the detached start states, the two rollouts and the reads are :func:`act_cons_rh.act_cons_term`'s, COPIED here (act_cons_rh.py stays sha-equal to ADD157's); a
test pins that the copy computes the same rollouts (par == the ACR term per pair)."""
from __future__ import annotations

import torch
from torch import Tensor

from tanitad.models import act_cons_rh as ACR
from tanitad.models import v8f_mini as M

TARGETS = ("scalar", "vector")
TARGET_DEFAULT = "scalar"                   # = the ADD157 / ADD180 / ADD182 term bit for bit
PROBE_FORM = "u_response_direction"
EPS_M = 1e-6                                # m: gradient floor inside the norm


def check_probe_vec(probe: dict) -> list:
    """The vector target needs the encoder-RESPONSE direction probe (w = u / (|u|^2 c), b = 0): w / |w|^2 of a forward-ridge probe is not a response direction."""
    bad = []
    form = (probe.get("meta") or {}).get("probe_form")
    if form != PROBE_FORM:
        bad.append(f"act_cons target vector needs a probe with meta.probe_form {PROBE_FORM!r}, the loaded probe declares {form!r}")
    if float(probe.get("b", 0.0)) != 0.0:
        bad.append(f"act_cons target vector needs a probe with b == 0.0, the loaded probe has b {probe.get('b')!r}")
    return bad


def beta_from_probe(probe: dict) -> Tensor:
    """beta = w / (w . w), float32 [D]; w . beta = 1."""
    w = probe["w"].float()
    return w / (w @ w)


def build_record_vec(w: float, max_off: float, cfg, model, probe: dict) -> dict:
    """The ADD157 level-2 record plus what the vector form was BUILT as (the G-DVB 'built' side)."""
    rec = ACR.build_record(w, max_off, cfg, model, probe)
    wv = probe["w"].float()
    rec.update({"target": "vector", "beta_norm": float(1.0 / float(torch.sqrt(wv @ wv))), "eps_m": EPS_M, "probe_form": (probe.get("meta") or {}).get("probe_form")})
    return rec


def act_cons_term_vec(model, adapt: Tensor, batch: dict, d: Tensor, max_off: float, probe: dict) -> dict:
    """The vector term on one batch (arguments and returns of :func:`act_cons_rh.act_cons_term` plus ``par`` / ``perp``: the detached means [m] of |par| and sqrt(perp2) over the valid pairs
    and reads). ``term`` exactly 0.0 with NO graph when nothing is valid. Float32, autocast off."""
    wm = model.wm
    st = wm.stack
    dev = adapt.device
    with torch.autocast(device_type=dev.type, enabled=False):
        starts = ACR.valid_starts(adapt.shape[1])
        valid = ACR.valid_mask(batch, starts, max_off).to(dev)                          # [B, S]
        rows = valid.any(1)
        n_valid = valid.sum().to(torch.float32)
        if not bool(rows.any()):
            z0 = torch.zeros((), dtype=torch.float32, device=dev)
            return {"term": z0, "n_valid": n_valid, "n_rows": z0.clone(), "par": z0.clone(), "perp": z0.clone()}
        with torch.no_grad():
            z1 = wm.z1(adapt.detach()[rows].float()).float()
            z2s = torch.stack([st.encoders[0](z1[:, s]) for s in starts], 0)             # [S, Br, D]: the level-2 START states, no gradient
        a_all = wm.scale_actions(batch["act"].to(dev)[rows].float())
        a_sub = torch.stack([a_all[:, s:s + ACR.L1_SPAN] for s in starts], 0)
        dr = d.to(dev).float()[rows]
        off = torch.stack([dr / float(M.WM_ACC_SCALE), torch.zeros_like(dr)], -1)
        S, Br = a_sub.shape[:2]
        flat = lambda x: x.reshape(S * Br, *x.shape[2:])                                 # noqa: E731
        with torch.no_grad():
            ref = st.rollout(2, flat(z2s), ACR.macro_actions(st, flat(a_sub)), context=ACR.CONTEXT)
        rolled = st.rollout(2, flat(z2s), ACR.macro_actions(st, flat(a_sub + off[None, :, None, :])), context=ACR.CONTEXT)
        w = probe["w"].to(dev).float()
        beta = w / (w @ w)
        vr = valid[rows].T.float().reshape(S * Br)
        dd = dr[None, :].expand(S, Br).reshape(S * Br)
        tot = rolled.new_zeros(())
        par_sum = rolled.new_zeros(()).detach()
        perp_sum = rolled.new_zeros(()).detach()
        for k, T in ACR.T_READS:
            r = (rolled[:, k - 1] - ref[:, k - 1]) + 0.5 * dd[:, None] * (T ** 2) * beta[None, :]     # [N, D]
            par = r @ w                                                                  # = the scalar residual
            r_perp = r - par[:, None] * beta[None, :]
            perp2 = (w @ w) * (r_perp * r_perp).sum(-1)
            per = torch.sqrt(par * par + perp2 + EPS_M ** 2)
            tot = tot + (per * vr).sum()
            par_sum = par_sum + (par.detach().abs() * vr).sum()
            perp_sum = perp_sum + (perp2.detach().clamp_min(0.0).sqrt() * vr).sum()
        den = len(ACR.T_READS) * n_valid.clamp_min(1.0)
        term = tot / den
    return {"term": term, "n_valid": n_valid, "n_rows": rows.sum().to(torch.float32), "par": par_sum / den, "perp": perp_sum / den}
