"""A2 G-LIVE control of PREREG_R10BEV_AMENDMENT1 / PREREG_R10WPS_AMENDMENT1 (MM, 2026-12-06): does a large term weight make the term's HEADS
dominate the GLOBAL gradient norm that the trainer clips (`clip_grad_norm_(model.parameters(), 10.0)`, refc_v3_train.py:12331)?

Per batch, with the term at w_cal and at 0 (same batch, same model state), report:
- the global pre-clip grad norm;
- the term heads' share of the global squared norm;
- the clip coefficient min(1, 10/||g||) and its ratio between the two settings (the effective step scale the rest of the model sees under the
  global clip).

COMMITTED READING (written in both amendments): head share of the global squared norm > 0.5 at w_cal on the MEAN over batches => the arm does
NOT launch until an Amendment 2 records the MM's decision. <= 0.5 => PASS; both numbers are reported beside the read.

The model and batches come from the sealed calibration provider (`r10bev_provider:provide` / `r10wps_provider:provide`): the warm-restarted A1
step-12,478 model, the minted argv's trainer, real windows. The provider forces the reading weight to 1.0 and the controller OFF; this probe then
sets the weight attribute itself, as `read_share` does. Precision is the trainer's own: plain backward, no fp32 replay, because the clip acts on
the trainer's grads.
Run it from a scratch dir, never inside the launch tree. PYTHONPATH = <tree>/stack:<tree>/stack/scripts.
Usage: python r10_headshare_probe.py --term bev|wps --w <w_cal> --ckpt <A1 step-12,478 ckpt.pt> --argv-json <argv> --out <json> [--n-batches 3]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

CLIP = 10.0
LIMIT = 0.5
HEAD_KEY = {"bev": "r10_bev_sem", "wps": "r10_wps"}


def grad_norms(model, head_key: str) -> tuple:
    """-> (global squared norm, head squared norm, n head params with grad) over every parameter that holds a grad."""
    g2 = h2 = 0.0
    nh = 0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        s = float(p.grad.detach().float().pow(2).sum())
        g2 += s
        if head_key in name:
            h2 += s
            nh += 1
    return g2, h2, nh


def one(model, run_loss, wattr: str, w: float, head_key: str) -> dict:
    setattr(model, wattr, float(w))
    model.zero_grad(set_to_none=True)
    losses = run_loss()
    losses["loss"].backward()
    if float(getattr(model, wattr)) != float(w):
        raise SystemExit("[headshare] the weight moved during the step")
    g2, h2, nh = grad_norms(model, head_key)
    g = math.sqrt(g2)
    model.zero_grad(set_to_none=True)
    return {"w": float(w), "global_norm": g, "head_norm": math.sqrt(h2), "head_share_sq": (h2 / g2) if g2 > 0 else float("nan"),
            "n_head_params_with_grad": nh, "clip_coef": min(1.0, CLIP / g) if g > 0 else 1.0}


def evaluate(model, run_losses, wattr: str, w_cal: float, head_key: str) -> dict:
    rows = []
    for i, rl in enumerate(run_losses):
        a, z = one(model, rl, wattr, w_cal, head_key), one(model, rl, wattr, 0.0, head_key)
        rows.append({"batch": i, "at_w_cal": a, "at_zero": z, "clip_coef_ratio": a["clip_coef"] / z["clip_coef"]})
    mean_share = sum(r["at_w_cal"]["head_share_sq"] for r in rows) / len(rows)
    if not all(r["at_w_cal"]["n_head_params_with_grad"] > 0 for r in rows):
        raise SystemExit("[headshare] the head received no gradient at w_cal: the probe did not reach the term (refusing to report a PASS on nothing)")
    return {"rows": rows, "mean_head_share_sq_at_w_cal": mean_share, "limit": LIMIT, "verdict": "PASS" if mean_share <= LIMIT else "BLOCK",
            "mean_clip_coef_ratio": sum(r["clip_coef_ratio"] for r in rows) / len(rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--term", choices=("bev", "wps"), required=True)
    ap.add_argument("--w", type=float, required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--argv-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-batches", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    if a.term == "bev":
        import r10bev_provider as P
        from tanitad.train import bev_dose_ctl as _b
        wattr = _b.WEIGHT_ATTR
    else:
        import r10wps_provider as P
        from tanitad.train import r10_dose_wire as _dw
        wattr = _dw.WEIGHT_ATTR["r10_wps"]
    ns = argparse.Namespace(ckpt=a.ckpt, argv_json=a.argv_json, out=a.out, n_readings=a.n_batches)
    prov = P.provide(ns)
    res = evaluate(prov.model, list(prov.run_losses), wattr, a.w, HEAD_KEY[a.term])
    res.update({"term": a.term, "w_cal": a.w, "weight_attr": wattr, "clip": CLIP, "provenance": dict(prov.meta), "elapsed_s": round(time.time() - t0, 1)})
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"ZZHEADSHARE-{res['verdict']}ZZ term {a.term} w {a.w} mean head share {res['mean_head_share_sq_at_w_cal']:.4f} "
          f"(limit {LIMIT}) mean clip-coef ratio {res['mean_clip_coef_ratio']:.4f}")
    return 0 if res["verdict"] == "PASS" else 3


if __name__ == "__main__":
    sys.exit(main())
