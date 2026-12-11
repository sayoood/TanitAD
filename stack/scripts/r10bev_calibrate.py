"""R10-BEV dose calibration (PREREG_R10BEV.md sec. 8 S2.2 / S2.3): the pre-launch measurement of the INITIAL weight and the clamp.

WHY (sec. 8 S2): `H-R9-E2-DOSECTL` is refuted -- at target 0.02 the dead-beat solve chased one-batch reading noise (sd ~0.02-0.03, as wide as
the band). The sealed form is K2DC02cl's: a NARROW clamp around a MEASURED weight. This driver measures it:

  1. A1's step-12,478 `ckpt.pt` (A1X-C's own start), the minted argv and code, controller OFF, the `r10_bev_sem` weight FIXED at 1.0.
  2. N = 6 share readings on 6 different batches: `grad_share.measure`, group `trunk`, on the fp32 REPLAY of the very step when the trunk is bf16
     (else on the step's own graph), prefix `dcbp_` -- the SAME calls `bev_dose_ctl.probe_before_forward` / `read_after_losses` make, minus the
     controller (this driver builds none and asserts the model carries none).
  3. s_cal = the MEAN of the six shares. w_cal = the controller's OWN `solve` (`map_dose_ctl.solve`, imported unchanged) at the target (0.10), over
     [0.1, 10] (the build's outer bounds), from the MEAN of the six recovered `(a1sq, a1b, B2)` triples (`map_dose_ctl.recover` at the fixed weight
     1.0). One deterministic call. `solve` clamps to the nearer end when no root lies inside: that IS the "clip into [0.1, 10]" and is reported.
  4. S2.3: bounds = [0.833 x w_cal, 1.167 x w_cal], each rounded to 3 significant digits (K2DC02cl's 2.5 / 3.0 and 3.5 / 3.0); the initial weight
     written into the argv is w_cal at 3 significant digits (it lies inside its own bounds; asserted).

WHY the mean of the recovered triples and not a function of s_cal alone: `solve` needs `(a1sq, a1b, B2)`; the share at the fixed weight is only one
number derived from them, so a root cannot be found from s_cal by itself. The mean of the six triples is the controller's own input averaged over
batches, i.e. what ONE firing would read if its reading noise were removed. s_cal and the share that triple predicts at w = 1.0 are both reported
(they differ by the nonlinearity of the share in the triple, not by a bug) beside the predicted share at w_cal.

OUTPUT: one JSON (`--out`): all six readings (share, the three norms the controller reads, the linearity error, the recovered triple), mean, sd (sample,
ddof 1), s_cal, w_cal, the clip, the predicted share at w_cal, the bounds, the argv strings, and the provenance the MM banks. It prints the two argv
strings to write into `launch_gate._R10B_DOSE_CAL` and `nt-r10bev-s0.argv.json` (both are `PENDING-CALIBRATION` until then).

THE BATCH / MODEL SIDE IS A PROVIDER, not code in this file: `--provider pkg.mod:fn` names a callable `fn(args) -> Provider` returning the built model
(warm-restarted from the checkpoint, the exact `train()` build), the `trunk` parameter groups, the trajectory weight and an iterator of
`run_losses` callables, one per batch (`lambda: compute_losses_v3(model, batch, device, ...)`, the callable the trainer hands `fp32_replay`). The
maths and the plumbing below are CPU-tested on a toy model (tests/test_r10bev_calibrate.py); the trainer-bound provider has NOT been run on real data.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple

_STACK = Path(__file__).resolve().parents[1]
if str(_STACK) not in sys.path:
    sys.path.insert(0, str(_STACK))

from tanitad.train import bev_dose_ctl as _bdc  # noqa: E402
from tanitad.train import grad_share as _gs  # noqa: E402
from tanitad.train import map_dose_ctl as _m  # noqa: E402

TERM = _bdc.TERM                       # r10_bev_sem
PREFIX = _bdc.PROBE_PREFIX             # dcbp_  (the controller's own probe prefix: the reading is the controller's, not the gs_ rows')
W_FIXED = 1.0                          # S2.2: the fixed initial weight of the readings
N_READINGS = 6                         # S2.2
TARGET = 0.10                          # S2.1
GROUP = "trunk"                        # S2.1
OUTER = (0.1, 10.0)                    # S2.2: the build's outer bounds; 10 = TransFuser's weight
REL_BOUNDS = (0.833, 1.167)            # S2.3: K2DC02cl's 2.5 / 3.0 and 3.5 / 3.0
PENDING = "PENDING-CALIBRATION"


class Provider(NamedTuple):
    model: Any                                      # the built, warm-restarted model (controller OFF: no `_r10_bev_dose_ctl`)
    groups: Mapping[str, list]                      # `grad_share.param_groups(model)` restricted to the reading group
    traj_weight: float                              # TRAJ_WEIGHT of the trainer
    run_losses: Iterable[Callable[[], dict]]        # one callable per batch: forward + losses, attached (the trainer's `compute_losses_v3` closure)
    meta: Mapping[str, Any]                         # provenance to bank: ckpt path + sha256, argv sha256, commit, step ...


def sig(x: float, n: int = 3) -> float:
    """`x` rounded to `n` significant digits (the S2.3 rule), as a float."""
    return float(f"{float(x):.{n}g}")


def sig_str(x: float, n: int = 3) -> str:
    """The argv string of `sig(x)`: the shortest decimal that parses back to it."""
    return repr(sig(x, n))


def read_share(model, run_losses: Callable[[], dict], groups: Mapping[str, list], traj_weight: float, *, w: float = W_FIXED,
               group: str = GROUP) -> dict:
    """ONE reading at the FIXED weight `w`, exactly as `bev_dose_ctl` takes it (hops 1 + 2 without the controller).

    bf16 trunk: `grad_share.fp32_replay` of the very step (`prefix=dcbp_`, only `r10_bev_sem` separated); otherwise `grad_share.measure` on the graph of
    `run_losses()`. Returns the flat `dcbp_*` row plus the three numbers the controller's `fire` reads and the triple `recover` gives at `w`."""
    if getattr(model, _bdc.MODEL_ATTR, None) is not None:
        raise SystemExit("[r10bev-cal] the model carries a dose controller: the calibration reads with the controller OFF (S2.2)")
    setattr(model, _bdc.WEIGHT_ATTR, float(w))
    weights = _gs.weights_of(model, traj_weight)
    if not (weights.get(TERM, 0.0) == float(w) and float(w) > 0.0):
        raise SystemExit(f"[r10bev-cal] the term weight read back as {weights.get(TERM)!r}, not {w!r}: the reading would not be at the fixed weight")
    if _gs.bf16_levers(model):
        probe = _gs.fp32_replay(model, run_losses, groups, weights, prefix=PREFIX, keep=(TERM,))
    else:
        losses = run_losses()
        probe = _gs.measure(_gs.term_tensors(losses, weights, (TERM,)), losses["loss"], groups, prefix=PREFIX)
    if float(getattr(model, _bdc.WEIGHT_ATTR)) != float(w):
        raise SystemExit("[r10bev-cal] the weight moved during the reading")
    p = PREFIX + group
    try:
        na, nt, pr = float(probe[f"{p}_norm_{TERM}"]), float(probe[f"{p}_norm_total"]), float(probe[f"{p}_proj_{TERM}"])
    except KeyError as e:
        raise SystemExit(f"[r10bev-cal] the probe row carries no {e.args[0]!r} (keys {sorted(probe)[:8]}...): the group {group!r} or the {TERM} term "
                         f"was not read -- refusing to calibrate on nothing")
    if not all(math.isfinite(v) for v in (na, nt, pr)) or na <= 0.0 or nt <= 0.0:
        raise SystemExit(f"[r10bev-cal] a non-finite or zero reading (|a| {na!r}, |g| {nt!r}, share {pr!r}): the term carries no gradient on {group!r}")
    rec = _m.recover(na, nt, pr, float(w))
    if not (rec["a1sq"] > 0.0 and rec["B2"] >= 0.0):
        raise SystemExit(f"[r10bev-cal] the recovered triple is degenerate ({rec}): the solve would be meaningless")
    return {"w": float(w), "share": pr, "norm_term": na, "norm_total": nt, "lin_rel_err": float(probe.get(f"{p}_lin_rel_err", float("nan"))),
            "a1sq": rec["a1sq"], "a1b": rec["a1b"], "B2": rec["B2"], "fp32_replay": bool(probe.get(f"{PREFIX}fp32_replay", 0.0))}


def calibrate(readings: list, *, target: float = TARGET, outer: tuple = OUTER, rel: tuple = REL_BOUNDS, w0: float = W_FIXED) -> dict:
    """S2.2 / S2.3 from the readings (pure, deterministic): -> the record."""
    n = len(readings)
    if n < 2:
        raise ValueError("need >= 2 readings for an sd")
    shares = [float(r["share"]) for r in readings]
    s_cal = sum(shares) / n
    sd = statistics.stdev(shares)
    mean = {k: sum(float(r[k]) for r in readings) / n for k in ("a1sq", "a1b", "B2")}
    lo, hi = outer
    w_cal, clipped = _m.solve(target, mean["a1sq"], mean["a1b"], mean["B2"], lo, hi)
    if not math.isfinite(w_cal):
        raise ValueError(f"the solve returned a non-finite weight from {mean}")
    pred = _m.share_at(w_cal, mean["a1sq"], mean["a1b"], mean["B2"])
    b_lo, b_hi = sig(rel[0] * w_cal), sig(rel[1] * w_cal)
    w_arg = sig(w_cal)
    if not (0.0 < b_lo <= w_arg <= b_hi):
        raise ValueError(f"the 3-significant-digit initial weight {w_arg} is outside its own bounds [{b_lo}, {b_hi}]")
    _m.parse_bounds(f"{b_lo!r},{b_hi!r}")
    edge = "lo" if clipped and w_cal <= lo * (1 + 1e-12) else "hi" if clipped and w_cal >= hi * (1 - 1e-12) else None
    return {"n_readings": n, "w_fixed": float(w0), "target": float(target), "group": GROUP, "outer_bounds": [lo, hi], "rel_bounds": list(rel),
            "shares": shares, "share_mean_s_cal": s_cal, "share_sd": sd,
            "share_min": min(shares), "share_max": max(shares),
            "recovered_mean": mean, "share_pred_at_w_fixed_from_mean_triple": _m.share_at(w0, mean["a1sq"], mean["a1b"], mean["B2"]),
            "w_cal": float(w_cal), "clipped_to_outer_bounds": bool(clipped), "clip_edge": edge, "share_pred_at_w_cal": pred,
            "w_argv": repr(w_arg), "bounds": [b_lo, b_hi], "bounds_argv": f"{b_lo!r},{b_hi!r}",
            "argv": {"--w-r10-bev-sem": repr(w_arg), "--r10-bev-w-bounds": f"{b_lo!r},{b_hi!r}", "--r10-bev-share-target": f"{target:.2f}",
                     "--r10-bev-share-every": "500", "--r10-bev-share-group": GROUP},
            "launch_gate__R10B_DOSE_CAL": {"w": repr(w_arg), "bounds": f"{b_lo!r},{b_hi!r}"}}


def run(provider: Provider, *, n: int = N_READINGS, target: float = TARGET) -> dict:
    """The six readings on the provider's batches (the first `n`), then `calibrate`."""
    readings = []
    for i, run_losses in enumerate(provider.run_losses):
        if i >= n:
            break
        r = read_share(provider.model, run_losses, provider.groups, provider.traj_weight)
        r["batch"] = i
        readings.append(r)
    if len(readings) != n:
        raise SystemExit(f"[r10bev-cal] the provider gave {len(readings)} batches, need {n}")
    rec = calibrate(readings, target=target)
    rec["readings"] = readings
    rec["provenance"] = dict(provider.meta)
    return rec


def _load_provider(spec: str, args) -> Provider:
    mod, _, fn = spec.partition(":")
    if not mod or not fn:
        raise SystemExit(f"--provider {spec!r} is not `module:function`")
    p = getattr(importlib.import_module(mod), fn)(args)
    if not isinstance(p, Provider):
        raise SystemExit(f"{spec} did not return a r10bev_calibrate.Provider (got {type(p).__name__})")
    return p


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--provider", required=True, help="`module:function` -> Provider (see the module docstring)")
    ap.add_argument("--ckpt", required=True, help="A1's step-12,478 ckpt.pt")
    ap.add_argument("--argv-json", required=True, help="the minted R10-BEV argv json (stamped into the record; its sha256 is banked)")
    ap.add_argument("--out", required=True, help="the calibration record (JSON)")
    ap.add_argument("--n-readings", type=int, default=N_READINGS)
    ap.add_argument("--target", type=float, default=TARGET)
    a = ap.parse_args(argv)
    prov = _load_provider(a.provider, a)
    rec = run(prov, n=a.n_readings, target=a.target)
    rec["provenance"].update({"ckpt": a.ckpt, "argv_json": a.argv_json,
                              "argv_json_sha256": hashlib.sha256(Path(a.argv_json).read_bytes()).hexdigest()})
    Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("shares", "share_mean_s_cal", "share_sd", "w_cal", "clipped_to_outer_bounds", "bounds", "argv")}, indent=1))
    print("write into launch_gate._R10B_DOSE_CAL and the argv:", json.dumps(rec["launch_gate__R10B_DOSE_CAL"]))
    return 0


if __name__ == "__main__":
    # Run as a script this module is `__main__`, but the provider does `from r10bev_calibrate import Provider`: without the alias that
    # imports a SECOND copy, its Provider is a different class, and _load_provider refuses a correct provider (MEASURED on Thor
    # 2026-12-06 16:05Z: "r10bev_provider:provide did not return a r10bev_calibrate.Provider (got Provider)", BEV rc=1). One module.
    sys.modules.setdefault("r10bev_calibrate", sys.modules[__name__])
    sys.exit(main())
