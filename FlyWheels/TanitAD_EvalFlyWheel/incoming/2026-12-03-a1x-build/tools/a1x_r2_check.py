"""A1X-C control R2: the EMA state in the STAGED ckpt.pt equals A1's model_ema.pt bit-exact (CPU; torch only).

How the trainer stores it (stack/scripts/refc_v3_train.py, read at 8cc8f869):
  * ckpt.pt['ema'] = WeightEMA.state_dict() = {"schema","decay","num_updates","shadow":{name: fp32 tensor}}  (_ema_ckpt_extra, ~5552)
  * model_ema.pt   = {"model": WeightEMA.model_state_dict(model) (state_dict keys, shadow values cast to the live dtype),
                      "step","ema_decay","num_updates","kind":"ema_model_only"}              (_save_ema_model, ~5742)
So per shadow name n: shadow[n].to(model_ema dtype) must be bit-equal to model_ema['model'][n]. Also checked: ckpt step ==
--expect-step (12478), ckpt['ema']['num_updates'] == model_ema['num_updates'], decay equal, and EVERY shadow name found in
model_ema (an unmapped name is a FAIL: a tied-weight alias would need a mapping, see --allow-unmapped).
Exit 0 = R2_PASS, 1 = FAIL, 2 = usage/IO. Writes --out JSON.   UNVERIFIED on the real A1 files (Thor is training).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:                         # ckpt.pt may carry non-tensor extras (rng state); trusted, our own file
        return torch.load(path, map_location="cpu", weights_only=False)


def check(ckpt: dict, ema_only: dict, expect_step: int | None, allow_unmapped: int = 0) -> dict:
    import torch
    reasons = []
    if expect_step is not None and int(ckpt.get("step", -1)) != int(expect_step):
        reasons.append(f"staged ckpt step {ckpt.get('step')!r} != expected {expect_step}")
    sd = ckpt.get("ema")
    if not isinstance(sd, dict) or "shadow" not in sd:
        return {"verdict": "FAIL", "reasons": reasons + ["staged ckpt.pt carries no ['ema']['shadow'] (EMA state absent)"], "n": 0}
    if ema_only.get("kind") != "ema_model_only":
        reasons.append(f"model_ema.pt kind {ema_only.get('kind')!r} != 'ema_model_only'")
    if int(sd["num_updates"]) != int(ema_only.get("num_updates", -1)):
        reasons.append(f"num_updates: ckpt {sd['num_updates']} != model_ema {ema_only.get('num_updates')}")
    if float(sd["decay"]) != float(ema_only.get("ema_decay", -1.0)):
        reasons.append(f"decay: ckpt {sd['decay']} != model_ema {ema_only.get('ema_decay')}")
    ref = ema_only["model"]
    unmapped, differ, n_ok = [], [], 0
    for name, t in sd["shadow"].items():
        if name not in ref:
            unmapped.append(name)
            continue
        r = ref[name]
        a = t.detach().to(device="cpu", dtype=r.dtype)
        # MM 2026-12-05: reshape(-1) BEFORE the byte view. A 0-dim tensor (a scalar parameter: A1's real checkpoint carries them) cannot be
        # `.view(torch.uint8)` -- "self.dim() cannot be 0 to view Float as Byte" -- which crashed R2 at A1X-C's first fire (bde8fb19, 06:59Z).
        if tuple(a.shape) != tuple(r.shape) or not torch.equal(a.contiguous().reshape(-1).view(torch.uint8) if a.numel() else a,
                                                               r.detach().contiguous().reshape(-1).view(torch.uint8) if r.numel() else r):
            differ.append(name)
        else:
            n_ok += 1
    if len(unmapped) > allow_unmapped:
        reasons.append(f"{len(unmapped)} shadow tensors not in model_ema.pt (e.g. {unmapped[:3]}), allowed {allow_unmapped}")
    if differ:
        reasons.append(f"{len(differ)} tensors differ bitwise (e.g. {differ[:3]})")
    if n_ok == 0:
        reasons.append("zero tensors compared (a probe that compared nothing is not a pass)")
    return {"verdict": "FAIL" if reasons else "R2_PASS", "reasons": reasons, "n_compared_bit_equal": n_ok,
            "n_differ": len(differ), "n_unmapped": len(unmapped), "num_updates": int(sd["num_updates"]), "decay": float(sd["decay"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--staged", required=True, help="the staged <A1X out>/ckpt.pt")
    ap.add_argument("--a1-ema", required=True, help="A1's nt-a1-s0/model_ema.pt")
    ap.add_argument("--expect-step", type=int, default=12478)
    ap.add_argument("--allow-unmapped", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    try:
        res = check(_load(a.staged), _load(a.a1_ema), a.expect_step, a.allow_unmapped)
    except Exception as e:                    # fail loud, never "pass by crash"
        print(f"[r2] ERROR {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    res.update(schema="a1x_r2/1", staged=a.staged, a1_ema=a.a1_ema)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(res))
    return 0 if res["verdict"] == "R2_PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
