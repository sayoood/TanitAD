"""r9_l2sp_calibrate.py -- FAM-1 FL2: the lambda of ``--w-trunk-l2sp`` at which the anchor term's SHARE of the ``core.encoder`` gradient equals a target (0.02).

CPU only; reads no FAM-1 number. lambda is written as a LITERAL into the arm's argv by the MM (``--w-trunk-l2sp <literal>``); it is never chosen from a FAM-1 result.

THE STATISTIC is the programme's own ``grad_share.measure`` projection, ``proj_t = <g_t, g_tot> / ||g_tot||^2`` (the shares of all terms sum to 1), read on the
``core.encoder`` group (``GROUP_PREFIXES["trunk"]``). With ``g_o`` the gradient of every NON-anchor loss term on the trainable ``core.encoder`` parameters (one batch, at the
branch's start state theta), ``a = 2 (theta - theta_0)`` and ``g_anchor = lambda a``:

    share(lambda) = <lambda a, g_o + lambda a> / ||g_o + lambda a||^2 = (lambda B + lambda^2 A) / (G + 2 lambda B + lambda^2 A),   A = ||a||^2, B = <a, g_o>, G = ||g_o||^2
    share(lambda) = t   <=>   (1 - t) A lambda^2 + (1 - 2 t) B lambda - t G = 0

The product of the roots is -t G / ((1 - t) A) < 0 for 0 < t < 1, G > 0, A > 0, so there is EXACTLY ONE positive root: the answer. Everything is accumulated in float64.

INPUTS (CLI): ``--model-ckpt`` (theta: a ckpt with ``{"model": state_dict}``, e.g. E3's final / the branch source), ``--ref-ckpt`` (theta_0: the refcv8 EMA-48,852 file), and the one
batch's non-anchor ``core.encoder`` gradient, given either as ``--grads FILE`` (a torch-saved ``{param_name: grad}``) or ``--grad-provider pkg.mod:callable`` (``callable(model_ckpt_path)
-> {param_name: grad}``; ``encoder_grads(model, loss)`` below is the helper such a callable uses). The tool needs the trainer's model and data to produce ``g_o`` itself; it deliberately
does not build them (that is Thor / dev-box work): it solves for lambda from the three inner products, which a test pins to a known analytic answer.

OUTPUT: a JSON record (``--out``) and the line ``LITERAL --w-trunk-l2sp <value>`` (4 significant digits; the record also carries the share the ROUNDED literal gives).
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys

ENCODER_PREFIX = "core.encoder."
TARGET_DEFAULT = 0.02


def share_at(lam: float, A: float, B: float, G: float) -> float:
    """The anchor term's share of the core.encoder gradient at weight ``lam`` (the grad_share ``proj`` statistic)."""
    den = G + 2.0 * lam * B + lam * lam * A
    return (lam * B + lam * lam * A) / den if den > 0 else float("nan")


def solve_lambda(A: float, B: float, G: float, target: float = TARGET_DEFAULT) -> float:
    """The unique positive lambda with ``share_at(lambda) == target``. REFUSES a degenerate input (A or G not > 0, target outside (0, 1))."""
    if not (0.0 < target < 1.0):
        raise ValueError(f"target {target!r} must lie in (0, 1)")
    if not (A > 0.0 and math.isfinite(A)):
        raise ValueError(f"||2(theta - theta_0)||^2 = {A!r}: the anchor term has no gradient at this state (theta == theta_0, e.g. step 0 of a FRESH run); "
                         f"calibrate at the branch's start state")
    if not (G > 0.0 and math.isfinite(G)) or not math.isfinite(B):
        raise ValueError(f"the non-anchor gradient has ||g_o||^2 = {G!r}, <a, g_o> = {B!r}: nothing to take a share of")
    qa, qb, qc = (1.0 - target) * A, (1.0 - 2.0 * target) * B, -target * G
    disc = qb * qb - 4.0 * qa * qc                                  # > 0: qa > 0 and qc < 0
    # the numerically stable positive root (no cancellation for either sign of qb)
    root = (-qb + math.sqrt(disc)) / (2.0 * qa) if qb <= 0 else (2.0 * (-qc)) / (qb + math.sqrt(disc))
    return float(root)


def inner_products(theta: dict, ref: dict, grads: dict) -> dict:
    """A = ||a||^2, B = <a, g_o>, G = ||g_o||^2 over the tensors named in ``grads`` (each must start with ``core.encoder.`` and exist, same shape, in theta and ref), float64."""
    import torch
    A = B = G = 0.0
    n_el = 0
    for name in sorted(grads):
        if not name.startswith(ENCODER_PREFIX):
            raise ValueError(f"gradient {name!r} is outside {ENCODER_PREFIX}*")
        for tag, d in (("model", theta), ("ref", ref)):
            if name not in d:
                raise ValueError(f"{name!r} is absent from the {tag} checkpoint")
        t, r, g = theta[name], ref[name], grads[name]
        if not (tuple(t.shape) == tuple(r.shape) == tuple(g.shape)):
            raise ValueError(f"{name}: shapes model {tuple(t.shape)} / ref {tuple(r.shape)} / grad {tuple(g.shape)} differ")
        a = 2.0 * (t.detach().to(torch.float64) - r.detach().to(torch.float64))
        go = g.detach().to(torch.float64)
        A += float((a * a).sum())
        B += float((a * go).sum())
        G += float((go * go).sum())
        n_el += int(go.numel())
    return {"A": A, "B": B, "G": G, "n_tensors": len(grads), "n_elements": n_el}


def calibrate(theta: dict, ref: dict, grads: dict, target: float = TARGET_DEFAULT, digits: int = 4) -> dict:
    ip = inner_products(theta, ref, grads)
    lam = solve_lambda(ip["A"], ip["B"], ip["G"], target)
    lit = float(f"{lam:.{digits}g}")
    return {"schema": "r9-l2sp-calibration-v1", "target_share": target, "lambda": lam, "literal": lit, "literal_text": f"{lit:g}",
            "share_at_lambda": share_at(lam, ip["A"], ip["B"], ip["G"]), "share_at_literal": share_at(lit, ip["A"], ip["B"], ip["G"]),
            "statistic": "grad_share proj = <g_anchor, g_total> / ||g_total||^2 on core.encoder (float64)", **ip}


def encoder_grads(model, loss) -> dict:
    """``{name: grad}`` of the scalar NON-anchor ``loss`` on the trainable ``core.encoder`` parameters (what ``--grads`` carries). ``loss`` must not contain the L2-SP term."""
    import torch
    params = {n: p for n, p in model.named_parameters() if n.startswith(ENCODER_PREFIX) and p.requires_grad}
    gr = torch.autograd.grad(loss, list(params.values()), retain_graph=False, allow_unused=True)
    return {n: (torch.zeros_like(p) if g is None else g.detach()) for (n, p), g in zip(params.items(), gr)}


def _load_state(path: str) -> dict:
    import torch
    st = torch.load(path, map_location="cpu", weights_only=False)
    sd = st.get("model", st) if isinstance(st, dict) else None
    if not isinstance(sd, dict) or not sd:
        raise SystemExit(f"{path}: no model state_dict")
    return sd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FAM-1 FL2: the lambda at which the L2-SP term's share of the core.encoder gradient equals --target.")
    ap.add_argument("--model-ckpt", required=True, help="theta: the branch's start state ({'model': state_dict})")
    ap.add_argument("--ref-ckpt", required=True, help="theta_0: the refcv8 EMA-48,852 model-only file")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--grads", help="torch file {param_name: grad}: the non-anchor core.encoder gradient of ONE batch at theta")
    g.add_argument("--grad-provider", help="pkg.mod:callable(model_ckpt_path) -> {param_name: grad}")
    ap.add_argument("--target", type=float, default=TARGET_DEFAULT)
    ap.add_argument("--out", help="write the JSON record here")
    a = ap.parse_args(argv)
    import torch
    if a.grads:
        grads = torch.load(a.grads, map_location="cpu", weights_only=False)
    else:
        mod, _, fn = a.grad_provider.partition(":")
        grads = getattr(importlib.import_module(mod), fn)(a.model_ckpt)
    rec = calibrate(_load_state(a.model_ckpt), _load_state(a.ref_ckpt), grads, a.target)
    rec["model_ckpt"], rec["ref_ckpt"] = a.model_ckpt, a.ref_ckpt
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))
    print(f"LITERAL --w-trunk-l2sp {rec['literal_text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
