#!/usr/bin/env python3
"""wire_mask_mutation.py -- MUTATE, do not inspect: does the head's `unobs` mask reach every consumer of the banded map?

CPU only, synthetic tensors, the READ commit's own code (C:/Users/Admin/e3read_work/code_10f780de90ba/stack). No model, no data.

For each consumer of ``out["perception"]["map_banded"]`` (the dict map_head_hires.py:1009 emits) we perturb the head's logits ONLY on
cells the emitted ``unobs`` marks (sdw / edge_h / drv / drv_sdf by +-40) and require the consumer's output to be BIT-IDENTICAL; the
CONTROL perturbs the same channels on OBSERVED cells and must CHANGE the output (else the probe is blind). A deliberate-regression
arm (the consumer with its mask removed) must FAIL the identity, proving the probe can see a leak.

  consumer                                   file:line (read commit 10f780de)              expectation
  W-MAP-1 critic_feature_banded              plan_wires_r9.py:36-64 (mask :55)            identity holds   (planner-side)
  W-MAP-2 channels_1m                        plan_wires_r9.py:80-95 (obs weighting :87-93) identity holds   (planner-side)
  scorer adapter planes_from_banded          tanitad/eval/map_planes.py:83-106             identity BROKEN  (the MAP-5 defect, reproduced)
  scorer adapter, PROPOSED fix (masked)      PATCH_map_planes_unobs_mask.diff               identity holds
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

STACK = Path("C:/Users/Admin/e3read_work/code_10f780de90ba/stack")
sys.path.insert(0, str(STACK))

import torch  # noqa: E402

from tanitad.eval import map_planes as MP  # noqa: E402
from tanitad.models import map_banded as MB  # noqa: E402
from tanitad.models import plan_wires_r9 as PW  # noqa: E402

torch.manual_seed(0)
X_MAX, Y_HALF, NEAR = 100.0, 30.0, 20.0                     # E3 = K2DC02: --r9-map-banded-near-m 20
GEOM = MB.band_geometry(X_MAX, Y_HALF, NEAR)
CI = {c: i for i, c in enumerate(MB.CHANNELS)}


def make_mb(B=2):
    lv = torch.rand(B, int(X_MAX / 0.25), int(2 * Y_HALF / 0.25)) > 0.3     # the lift's validity at 0.25 m (random; ~30 % unobserved)
    lv[:, :8] = False                                                        # a blind strip right in front of the ego (0-2 m), as on the car
    un = MB.unobs_masks(lv, GEOM)
    logits = [torch.randn(B, MB.N_CHANNELS, g.rows, g.cols) for g in GEOM]
    return {"logits": logits, "unobs": un}


def perturb(mb, where: str, chans=("sdw", "edge_h", "drv", "drv_sdf"), amount=40.0):
    out = {"logits": [z.clone() for z in mb["logits"]], "unobs": mb["unobs"]}
    for z, u in zip(out["logits"], mb["unobs"]):
        m = u if where == "unobs" else ~u
        for c in chans:
            zc = z[:, CI[c]]
            zc[m] = zc[m] + (amount if c != "drv" else -amount)
    return out


def paths_through_blind(B=2, N=16, S=8):
    x = torch.linspace(0.5, 30.0, S)[None, None, :].expand(B, N, S)
    y = (torch.rand(B, N, 1) - 0.5) * 6.0 * torch.linspace(0, 1, S)[None, None, :]
    return torch.stack([x, y], -1)


def no_mask_channels_1m(mb):
    """DELIBERATE REGRESSION: channels_1m with the observed weighting removed (every sub-cell counts)."""
    ones = {"logits": mb["logits"], "unobs": [torch.zeros_like(u) for u in mb["unobs"]]}
    return PW.channels_1m(ones)


def masked_planes(mb):
    """The PROPOSED adapter fix (PATCH_map_planes_unobs_mask.diff), applied in-process: psw / pedge -> 0 and code -> 0 (nocls = UNKNOWN,
    mapsel_lib.py:6) on unobs cells; pdrv untouched (MAP-4 / the drivable readers are a separate decision)."""
    p = MP.planes_from_banded(mb, x_max_m=X_MAX, y_half_m=Y_HALF, near_m=NEAR)
    un = p.unobs
    return MP.MapPlanes(p.pdrv, p.pedge.masked_fill(un, 0.0), p.psw.masked_fill(un, 0.0), p.code.masked_fill(un, 0), un, p.source, p.unobs_source)


def same(a, b) -> bool:
    if isinstance(a, (tuple, list)) or hasattr(a, "_fields"):
        return all(same(x, y) for x, y in zip(a, b) if x is not None and not isinstance(x, str))
    return bool(torch.equal(a, b))


def run():
    mb = make_mb()
    pu, po = perturb(mb, "unobs"), perturb(mb, "obs")
    paths = paths_through_blind()
    planes = lambda m: MP.planes_from_banded(m, x_max_m=X_MAX, y_half_m=Y_HALF, near_m=NEAR)    # noqa: E731
    sw_flags_on_unobs = lambda p: int(((p.psw >= 127.5 / 255) & p.unobs).sum())                # noqa: E731
    consumers = {
        "W-MAP-1 critic_feature_banded": lambda m: PW.critic_feature_banded(paths, m),
        "W-MAP-2 channels_1m": PW.channels_1m,
        "REGRESSION channels_1m without obs weighting": no_mask_channels_1m,
        "scorer planes_from_banded (read commit)": lambda m: tuple(planes(m))[1:4],
        "scorer planes_from_banded + PROPOSED mask": lambda m: tuple(masked_planes(m))[1:4],
    }
    res = {}
    for name, fn in consumers.items():
        base, u, o = fn(mb), fn(pu), fn(po)
        res[name] = {"unobs_perturbation_bit_identical": same(base, u), "observed_perturbation_changes_output": not same(base, o)}
    res["MAP-5 count on the synthetic raster (read-commit adapter)"] = sw_flags_on_unobs(planes(mb))
    res["MAP-5 count on the synthetic raster (PROPOSED masked adapter)"] = sw_flags_on_unobs(masked_planes(mb))
    exp = {"W-MAP-1 critic_feature_banded": (True, True), "W-MAP-2 channels_1m": (True, True),
           "REGRESSION channels_1m without obs weighting": (False, True),
           "scorer planes_from_banded (read commit)": (False, True), "scorer planes_from_banded + PROPOSED mask": (True, True)}
    verdict = {k: (res[k]["unobs_perturbation_bit_identical"], res[k]["observed_perturbation_changes_output"]) == v for k, v in exp.items()}
    verdict["MAP-5 synthetic: read commit > 0, fix == 0"] = (res["MAP-5 count on the synthetic raster (read-commit adapter)"] > 0
                                                            and res["MAP-5 count on the synthetic raster (PROPOSED masked adapter)"] == 0)
    return {"schema": "e3diag-wire-mask-mutation-v1", "stack": str(STACK), "geom": [g._asdict() if hasattr(g, "_asdict") else str(g) for g in GEOM],
            "results": res, "expected": {k: {"unobs_identity": v[0], "observed_changes": v[1]} for k, v in exp.items()},
            "all_as_expected": all(verdict.values()), "per_check": verdict}


if __name__ == "__main__":
    out = run()
    s = json.dumps(out, indent=1, default=str)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(s, encoding="utf-8")
    print(s)
    sys.exit(0 if out["all_as_expected"] else 1)
